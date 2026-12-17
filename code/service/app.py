import asyncio
import base64
import io
import json
import logging
import mimetypes
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from .batcher import DynamicMicroBatcher, QueueFullError
from .config import PipelineConfig
from .media_store import (
    LocalStaticMediaStore,
    MediaStore,
    b64_to_png_bytes,
    create_media_store,
)
from .review_store import (
    CaseNotFoundError,
    InvalidStateTransitionError,
    ReviewStore,
)
from .schemas import DRUPrediction
from .task_queue import TaskBroker, create_task_broker
from .vlm_reporter import DRUReportGenerator, StructuredClinicalReport
from .worker import AsyncAnalysisWorker

if TYPE_CHECKING:
    from .pipeline import DRUPipeline as DRUPipelineType

try:
    from .pipeline import DRUPipeline
except ImportError:
    DRUPipeline = None  # type: ignore[assignment]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("dru.service")

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/tiff"}
_CHUNK_SIZE_BYTES = 1024 * 1024

_cfg: Optional[PipelineConfig] = None
_pipeline: Optional["DRUPipelineType"] = None
_semaphore: Optional[asyncio.Semaphore] = None
_batcher: Optional[DynamicMicroBatcher] = None
_media_store: Optional[MediaStore] = None
_reporter: Optional[DRUReportGenerator] = None
_review_store: Optional[ReviewStore] = None
_task_broker: Optional[TaskBroker] = None
_async_worker: Optional[AsyncAnalysisWorker] = None


class AnalyzeTaskResponse(BaseModel):
    task_id: str
    case_id: str
    filename: str
    status: str
    original_image_url: Optional[str] = None
    events_url: str
    result_url: str


class PredictResponse(BaseModel):
    filename: str
    bbox: List[int]
    detection_score: float
    radius_label: int
    radius_probs: List[float]
    ulna_label: int
    ulna_probs: List[float]
    needs_review: bool
    warnings: List[str]
    timings_ms: Dict[str, float]


class ReportPredictResponse(PredictResponse):
    case_id: str
    review_status: str
    report: StructuredClinicalReport
    roi_image_url: Optional[str] = None
    overlay_image_url: Optional[str] = None
    roi_crop_b64: Optional[str] = None
    mask_overlay_b64: Optional[str] = None


class ClaimRequest(BaseModel):
    reviewer: str


class DecisionRequest(BaseModel):
    action: Literal["APPROVE", "CORRECT", "REJECT"]
    reviewer: str
    comment: str = ""
    final_radius_label: Optional[int] = None
    final_ulna_label: Optional[int] = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class CaseChatRequest(BaseModel):
    message: str
    history: List[ChatTurn] = Field(default_factory=list)


class ReevaluateRequest(BaseModel):
    bbox: List[int]
    reviewer: str = "reviewer"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cfg, _pipeline, _semaphore, _batcher, _media_store, _reporter, _review_store
    global _task_broker, _async_worker
    backend = os.getenv("DRU_BACKEND", "pytorch").lower()
    cfg = PipelineConfig.from_env()
    _cfg = cfg
    _semaphore = asyncio.Semaphore(cfg.max_concurrency)
    _media_store = create_media_store(cfg)
    _reporter = DRUReportGenerator(
        api_base=cfg.vlm_api_base,
        api_key=cfg.vlm_api_key,
        model=cfg.vlm_model,
        timeout_s=cfg.vlm_timeout_s,
    )
    _review_store = ReviewStore(cfg.review_db_path)
    _task_broker = create_task_broker(cfg)
    await _task_broker.start()

    if cfg.load_models:
        if DRUPipeline is None:
            raise RuntimeError(
                "DRUPipeline is unavailable in gateway-only environment; set DRU_LOAD_MODELS=false"
            )
        _pipeline = DRUPipeline(config=cfg, backend=backend, precision=cfg.precision)  # type: ignore[arg-type]
        if cfg.dynamic_batching:
            _batcher = DynamicMicroBatcher(
                pipeline=_pipeline,
                semaphore=_semaphore,
                max_batch_size=cfg.batch_max_size,
                max_wait_ms=cfg.batch_max_wait_ms,
                max_queue_size=cfg.batch_max_queue_size,
            )
            await _batcher.start()
        else:
            _batcher = None

        if cfg.worker_mode == "embedded":
            _async_worker = AsyncAnalysisWorker(
                broker=_task_broker,
                pipeline=_pipeline,
                media_store=_media_store,
                reporter=_reporter,
                review_store=_review_store,
                semaphore=_semaphore,
                max_retries=cfg.task_max_retries,
            )
            await _async_worker.start()
        else:
            _async_worker = None
    else:
        _pipeline = None
        _batcher = None
        _async_worker = None

    logger.info(
        "DRU service started (load_models=%s, backend=%s, precision=%s, queue=%s, worker_mode=%s, media=%s, vlm=%s)",
        cfg.load_models,
        _pipeline.backend if _pipeline else "gateway",
        _pipeline.precision if _pipeline else "n/a",
        _task_broker.backend_name,
        cfg.worker_mode,
        _media_store.backend_name,
        _reporter.is_vlm_configured,
    )
    yield
    if _async_worker is not None:
        await _async_worker.stop()
        _async_worker = None
    if _batcher is not None:
        await _batcher.stop()
        _batcher = None
    if _task_broker is not None:
        await _task_broker.close()
        _task_broker = None
    _pipeline = None
    _semaphore = None
    _media_store = None
    _reporter = None
    _review_store = None
    _cfg = None


app = FastAPI(
    title="DRU X-Ray Bone Grading & Clinical Report Service",
    description="In-memory three-stage CV pipeline + Redis Streams/SSE async orchestration + VLM reporting + HITL review FSM.",
    version="1.3.0",
    lifespan=lifespan,
)

_cors_raw = os.getenv("DRU_CORS_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    t0 = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s method=%s path=%s status=%d duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


async def _read_and_validate_image(file: UploadFile, max_bytes: int) -> Image.Image:
    filename = file.filename or "upload"
    if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{file.content_type}' for '{filename}'. Allowed: {sorted(ALLOWED_MIME_TYPES)}",
        )

    buf = bytearray()
    while True:
        chunk = await file.read(_CHUNK_SIZE_BYTES)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File '{filename}' exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)",
            )

    try:
        img = Image.open(io.BytesIO(bytes(buf)))
        img.load()
        return img
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid image file '{filename}': {exc}"
        ) from exc


def _require_ready() -> None:
    if _pipeline is None or _cfg is None or _semaphore is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")


def _require_review_ready() -> ReviewStore:
    if _review_store is None:
        raise HTTPException(status_code=503, detail="Review store not initialized")
    return _review_store


def _require_broker() -> TaskBroker:
    if _task_broker is None:
        raise HTTPException(status_code=503, detail="Task broker not initialized")
    return _task_broker


_SAFE_MEDIA_STEM_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _extract_media_name_from_url(url: Optional[str], fallback: str) -> str:
    """Extract media artifact stem (e.g. 'roi_a1b2c3d4') from a local or S3 URL."""
    if not url:
        return fallback
    clean = url.split("?", 1)[0].rstrip("/")
    name = Path(clean).name
    stem = name[:-4] if name.lower().endswith(".png") else name
    if _SAFE_MEDIA_STEM_RE.match(stem):
        return stem
    return fallback


@app.get("/health")
async def health() -> Dict[str, Any]:
    if _cfg is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    queue_stats = await _task_broker.stats() if _task_broker else {"backend": "none"}
    payload: Dict[str, Any] = {
        "status": "ok",
        "models_loaded": _pipeline is not None,
        "backend": _pipeline.backend if _pipeline else "gateway",
        "precision": _pipeline.precision if _pipeline else "n/a",
        "device": str(_pipeline.device) if _pipeline else "n/a",
        "max_concurrency": _cfg.max_concurrency,
        "media_backend": _media_store.backend_name if _media_store else "none",
        "queue_backend": _task_broker.backend_name if _task_broker else "none",
        "worker_mode": _cfg.worker_mode,
        "queue_stats": queue_stats,
        "vlm_configured": _reporter.is_vlm_configured if _reporter else False,
        "dynamic_batching": _batcher.stats() if _batcher else {"enabled": False},
    }
    if _pipeline is not None and _pipeline.backend == "onnx":
        payload["providers"] = _pipeline.active_providers
    return payload


@app.post("/tasks/analyze", response_model=AnalyzeTaskResponse, status_code=202)
async def submit_async_analysis(file: UploadFile = File(...)) -> AnalyzeTaskResponse:
    if _cfg is None or _media_store is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    broker = _require_broker()
    filename = file.filename or "upload"
    max_bytes = _cfg.max_file_size_mb * 1024 * 1024
    img = await _read_and_validate_image(file, max_bytes)

    def _encode_png(im: Image.Image) -> bytes:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()

    png_bytes = await run_in_threadpool(_encode_png, img)
    task_id = str(uuid.uuid4())
    case_id = task_id
    original_url = await run_in_threadpool(_media_store.save_png, case_id, "original", png_bytes)
    await broker.enqueue(
        task_id=task_id,
        case_id=case_id,
        filename=filename,
        original_image_url=original_url,
    )
    return AnalyzeTaskResponse(
        task_id=task_id,
        case_id=case_id,
        filename=filename,
        status="QUEUED",
        original_image_url=original_url,
        events_url=f"/tasks/{task_id}/events",
        result_url=f"/tasks/{task_id}",
    )


@app.get("/tasks")
async def list_tasks(limit: int = Query(30, ge=1, le=100)) -> Dict[str, Any]:
    broker = _require_broker()
    items = await broker.list_tasks(limit=limit)
    return {"total": len(items), "items": items}


@app.get("/tasks/{task_id}")
async def get_task_status(task_id: str) -> Dict[str, Any]:
    broker = _require_broker()
    snap = await broker.get_task(task_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")
    return snap


@app.get("/tasks/{task_id}/events")
async def stream_task_events(
    task_id: str,
    request: Request,
    last_event_id: Optional[str] = Query(None),
) -> StreamingResponse:
    broker = _require_broker()
    snap = await broker.get_task(task_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")
    resume_id = request.headers.get("last-event-id") or last_event_id

    async def _event_generator():
        async for ev in broker.subscribe_events(task_id, last_event_id=resume_id):
            if await request.is_disconnected():
                break
            if ev is None:
                yield ": heartbeat\n\n"
            else:
                payload = json.dumps(ev.to_dict(), ensure_ascii=False)
                yield f"id: {ev.event_id}\nevent: stage\ndata: {payload}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/media/{case_id}/{filename}")
def get_local_media(case_id: str, filename: str) -> FileResponse:
    if not isinstance(_media_store, LocalStaticMediaStore):
        raise HTTPException(status_code=404, detail="Local static media endpoint is disabled")
    try:
        target = _media_store.resolve_local_path(case_id, filename)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    return FileResponse(path=target, media_type="image/png")


async def _run_single_inference(
    img: Image.Image, return_visuals: bool = False
) -> DRUPrediction:
    _require_ready()
    try:
        if _batcher is not None:
            return await _batcher.submit(
                img,
                return_visuals=return_visuals,
                timeout_s=_cfg.inference_timeout_s,  # type: ignore[union-attr]
            )
        async with _semaphore:  # type: ignore[union-attr]
            return await asyncio.wait_for(
                run_in_threadpool(_pipeline.predict, img, return_visuals),  # type: ignore[union-attr]
                timeout=_cfg.inference_timeout_s,  # type: ignore[union-attr]
            )
    except QueueFullError as exc:
        raise HTTPException(
            status_code=503,
            detail="Inference queue is full; please retry later",
            headers={"Retry-After": "1"},
        ) from exc
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Inference timed out") from exc


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    _require_ready()
    max_bytes = _cfg.max_file_size_mb * 1024 * 1024  # type: ignore[union-attr]
    img = await _read_and_validate_image(file, max_bytes)
    result = await _run_single_inference(img, return_visuals=False)
    return PredictResponse(filename=file.filename or "upload", **result.to_dict())


@app.post("/predict/batch", response_model=List[PredictResponse])
async def predict_batch(files: List[UploadFile] = File(...)) -> List[PredictResponse]:
    _require_ready()
    if not files or len(files) > _cfg.max_batch_files:  # type: ignore[union-attr]
        raise HTTPException(
            status_code=400,
            detail=f"Batch size must be between 1 and {_cfg.max_batch_files}, got {len(files)}",
        )

    max_bytes = _cfg.max_file_size_mb * 1024 * 1024  # type: ignore[union-attr]
    images: List[Image.Image] = []
    filenames: List[str] = []
    for f in files:
        images.append(await _read_and_validate_image(f, max_bytes))
        filenames.append(f.filename or "upload")

    try:
        async with _semaphore:  # type: ignore[union-attr]
            results = await asyncio.wait_for(
                run_in_threadpool(
                    _pipeline.predict_batch, images, _cfg.max_batch_size  # type: ignore[union-attr]
                ),
                timeout=_cfg.inference_timeout_s,  # type: ignore[union-attr]
            )
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Batch inference timed out") from exc

    return [
        PredictResponse(filename=fname, **res.to_dict())
        for fname, res in zip(filenames, results)
    ]


@app.post("/predict/report", response_model=ReportPredictResponse)
async def predict_with_report(
    file: UploadFile = File(...),
    include_images: bool = Query(False, description="Include base64 ROI crop and mask overlay in response"),
) -> ReportPredictResponse:
    _require_ready()
    store = _require_review_ready()
    if _reporter is None or _media_store is None:
        raise HTTPException(status_code=503, detail="Reporter or media store not initialized")

    filename = file.filename or "upload"
    max_bytes = _cfg.max_file_size_mb * 1024 * 1024  # type: ignore[union-attr]
    img = await _read_and_validate_image(file, max_bytes)
    result = await _run_single_inference(img, return_visuals=True)

    case_id = str(uuid.uuid4())
    roi_url: Optional[str] = None
    overlay_url: Optional[str] = None
    if result.roi_crop_b64:
        roi_url = await run_in_threadpool(
            _media_store.save_png, case_id, "roi", b64_to_png_bytes(result.roi_crop_b64)
        )
    if result.mask_overlay_b64:
        overlay_url = await run_in_threadpool(
            _media_store.save_png,
            case_id,
            "overlay",
            b64_to_png_bytes(result.mask_overlay_b64),
        )

    vlm_roi = result.roi_crop_b64 if _reporter.is_vlm_configured else None
    vlm_overlay = result.mask_overlay_b64 if _reporter.is_vlm_configured else None
    report = await run_in_threadpool(_reporter.generate, result, vlm_roi, vlm_overlay)
    case = await run_in_threadpool(
        store.create_case,
        filename,
        result,
        report,
        case_id=case_id,
        roi_image_url=roi_url,
        overlay_image_url=overlay_url,
    )

    payload = result.to_dict()
    if not include_images:
        payload["roi_crop_b64"] = None
        payload["mask_overlay_b64"] = None

    return ReportPredictResponse(
        filename=filename,
        case_id=case["case_id"],
        review_status=case["status"],
        report=report,
        roi_image_url=roi_url,
        overlay_image_url=overlay_url,
        **payload,
    )


@app.get("/reviews")
async def list_reviews(
    status: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    store = _require_review_ready()
    return await run_in_threadpool(store.list_cases, status, limit, offset)


@app.get("/reviews/export/feedback")
async def export_review_feedback() -> Dict[str, Any]:
    store = _require_review_ready()
    items = await run_in_threadpool(store.export_feedback)
    return {"total": len(items), "items": items}


@app.get("/reviews/{case_id}")
async def get_review_case(case_id: str) -> Dict[str, Any]:
    store = _require_review_ready()
    try:
        return await run_in_threadpool(store.get_case, case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/reviews/{case_id}/claim")
async def claim_review_case(case_id: str, req: ClaimRequest) -> Dict[str, Any]:
    store = _require_review_ready()
    try:
        return await run_in_threadpool(store.claim_case, case_id, req.reviewer)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidStateTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/reviews/{case_id}/decision")
async def submit_review_decision(case_id: str, req: DecisionRequest) -> Dict[str, Any]:
    store = _require_review_ready()
    try:
        return await run_in_threadpool(
            store.submit_decision,
            case_id,
            req.action,
            req.reviewer,
            req.comment,
            req.final_radius_label,
            req.final_ulna_label,
        )
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidStateTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/reviews/{case_id}/chat/stream")
async def stream_review_case_chat(
    case_id: str,
    req: CaseChatRequest,
    request: Request,
) -> StreamingResponse:
    store = _require_review_ready()
    if _reporter is None:
        raise HTTPException(status_code=503, detail="Reporter not initialized")
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Chat message cannot be empty")
    try:
        case = await run_in_threadpool(store.get_case, case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    roi_b64: Optional[str] = None
    overlay_b64: Optional[str] = None
    if _reporter.is_vlm_configured and _media_store is not None:
        roi_name = _extract_media_name_from_url(case.get("roi_image_url"), "roi")
        overlay_name = _extract_media_name_from_url(case.get("overlay_image_url"), "overlay")
        for candidates, target in (([roi_name, "roi"], "roi"), ([overlay_name, "overlay"], "overlay")):
            for cand in dict.fromkeys(candidates):
                try:
                    raw = await run_in_threadpool(_media_store.load_bytes, case_id, cand)
                    encoded = base64.b64encode(raw).decode("ascii")
                    if target == "roi":
                        roi_b64 = encoded
                    else:
                        overlay_b64 = encoded
                    break
                except Exception:
                    continue

    history_dicts = [{"role": t.role, "content": t.content} for t in req.history]
    stream_iter = _reporter.stream_case_chat(
        case=case,
        message=req.message.strip(),
        history=history_dicts,
        roi_crop_b64=roi_b64,
        mask_overlay_b64=overlay_b64,
    )

    async def _chat_event_generator():
        try:
            async for item in stream_iter:
                if await request.is_disconnected():
                    logger.info("Client disconnected during case chat stream (case_id=%s); aborting", case_id)
                    break
                ev_name = item["event"]
                payload = json.dumps(item["data"], ensure_ascii=False)
                yield f"event: {ev_name}\ndata: {payload}\n\n"
        finally:
            aclose = getattr(stream_iter, "aclose", None)
            if callable(aclose):
                await aclose()

    return StreamingResponse(
        _chat_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/reviews/{case_id}/reevaluate")
async def reevaluate_review_case(
    case_id: str,
    req: ReevaluateRequest,
) -> Any:
    store = _require_review_ready()
    if _media_store is None or _cfg is None:
        raise HTTPException(status_code=503, detail="Service dependencies not initialized")
    if len(req.bbox) != 4 or req.bbox[2] <= req.bbox[0] or req.bbox[3] <= req.bbox[1]:
        raise HTTPException(
            status_code=400,
            detail="bbox must be [xmin, ymin, xmax, ymax] with xmax > xmin and ymax > ymin",
        )
    try:
        case = await run_in_threadpool(store.get_case, case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        raw_bytes = await run_in_threadpool(_media_store.load_bytes, case_id, "original")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Original X-ray image unavailable for case '{case_id}': {exc}",
        ) from exc

    actor = req.reviewer.strip() or "reviewer"

    # Gateway mode (DRU_LOAD_MODELS=false): dispatch manual ROI re-evaluation to Redis/async worker
    if _pipeline is None:
        broker = _require_broker()
        task_id = str(uuid.uuid4())
        await broker.enqueue(
            task_id=task_id,
            case_id=case_id,
            filename=case["filename"],
            original_image_url=case.get("original_image_url"),
            manual_bbox=req.bbox,
            actor=actor,
            is_reeval=True,
        )
        return JSONResponse(
            status_code=202,
            content={
                "async": True,
                "task_id": task_id,
                "case_id": case_id,
                "filename": case["filename"],
                "status": "QUEUED",
                "original_image_url": case.get("original_image_url"),
                "events_url": f"/tasks/{task_id}/events",
                "result_url": f"/tasks/{task_id}",
            },
        )

    if _reporter is None or _semaphore is None:
        raise HTTPException(status_code=503, detail="Service dependencies not initialized")

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Original X-ray image unavailable for case '{case_id}': {exc}",
        ) from exc

    try:
        async with _semaphore:
            pred, artifacts = await asyncio.wait_for(
                run_in_threadpool(_pipeline.predict_from_bbox, img, req.bbox),
                timeout=_cfg.inference_timeout_s,
            )
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="ROI re-evaluation timed out") from exc

    rev = uuid.uuid4().hex[:8]

    def _save_optional(name: str, data: Optional[bytes]) -> Optional[str]:
        if not data:
            return None
        return _media_store.save_png(case_id, name, data)

    roi_url = await run_in_threadpool(_save_optional, f"roi_{rev}", artifacts.get("roi_png"))
    ulna_mask_url = await run_in_threadpool(
        _save_optional, f"ulna_mask_{rev}", artifacts.get("ulna_mask_png")
    )
    radius_mask_url = await run_in_threadpool(
        _save_optional, f"radius_mask_{rev}", artifacts.get("radius_mask_png")
    )
    overlay_url = await run_in_threadpool(
        _save_optional, f"overlay_{rev}", artifacts.get("overlay_png")
    )

    vlm_roi = pred.roi_crop_b64 if _reporter.is_vlm_configured else None
    vlm_overlay = pred.mask_overlay_b64 if _reporter.is_vlm_configured else None
    report = await run_in_threadpool(_reporter.generate, pred, vlm_roi, vlm_overlay)

    try:
        return await run_in_threadpool(
            store.update_case_reeval,
            case_id,
            pred,
            report,
            roi_url,
            overlay_url,
            ulna_mask_url,
            radius_mask_url,
            artifacts.get("contours"),
            artifacts.get("image_meta"),
            actor,
            req.bbox,
        )
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/workbench", include_in_schema=False)
def redirect_workbench() -> RedirectResponse:
    return RedirectResponse(url="/workbench/", status_code=307)


@app.get("/workbench/{asset_path:path}")
def serve_workbench(asset_path: str = "index.html") -> FileResponse:
    if _cfg is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    dist_dir = _cfg.frontend_dist_dir.resolve()
    index_file = dist_dir / "index.html"
    if not index_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Frontend workbench is not built yet. Run `npm run build` in frontend/.",
        )
    rel = asset_path.lstrip("/") or "index.html"
    candidate = (dist_dir / rel).resolve()
    if dist_dir not in candidate.parents and candidate != dist_dir:
        raise HTTPException(status_code=404, detail="Invalid asset path")
    target = candidate if candidate.is_file() else index_file
    media_type, _ = mimetypes.guess_type(str(target))
    return FileResponse(path=target, media_type=media_type)
