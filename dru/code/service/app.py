import asyncio
import io
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from .batcher import DynamicMicroBatcher, QueueFullError
from .config import PipelineConfig
from .media_store import (
    LocalStaticMediaStore,
    MediaStore,
    b64_to_png_bytes,
    create_media_store,
)
from .pipeline import DRUPipeline, DRUPrediction
from .review_store import (
    CaseNotFoundError,
    InvalidStateTransitionError,
    ReviewStore,
)
from .vlm_reporter import DRUReportGenerator, StructuredClinicalReport

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("dru.service")

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/tiff"}
_CHUNK_SIZE_BYTES = 1024 * 1024

_cfg: Optional[PipelineConfig] = None
_pipeline: Optional[DRUPipeline] = None
_semaphore: Optional[asyncio.Semaphore] = None
_batcher: Optional[DynamicMicroBatcher] = None
_media_store: Optional[MediaStore] = None
_reporter: Optional[DRUReportGenerator] = None
_review_store: Optional[ReviewStore] = None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cfg, _pipeline, _semaphore, _batcher, _media_store, _reporter, _review_store
    backend = os.getenv("DRU_BACKEND", "pytorch").lower()
    precision = os.getenv("DRU_PRECISION", "fp32").lower()
    device = os.getenv("DRU_DEVICE", "cuda:0")
    default_cfg = PipelineConfig()
    review_db = Path(os.getenv("DRU_REVIEW_DB_PATH", str(default_cfg.review_db_path)))
    media_dir = Path(os.getenv("DRU_MEDIA_DIR", str(default_cfg.media_dir)))

    cfg = PipelineConfig(
        device=device,
        precision=precision,
        max_concurrency=max(1, int(os.getenv("DRU_MAX_CONCURRENCY", "1"))),
        inference_timeout_s=float(os.getenv("DRU_INFERENCE_TIMEOUT_S", "30.0")),
        max_file_size_mb=max(1, int(os.getenv("DRU_MAX_FILE_SIZE_MB", "10"))),
        max_batch_files=max(1, int(os.getenv("DRU_MAX_BATCH_FILES", "16"))),
        max_batch_size=max(1, int(os.getenv("DRU_MAX_BATCH_SIZE", "8"))),
        dynamic_batching=_env_bool("DRU_DYNAMIC_BATCHING", default_cfg.dynamic_batching),
        batch_max_size=max(1, int(os.getenv("DRU_BATCH_MAX_SIZE", str(default_cfg.batch_max_size)))),
        batch_max_wait_ms=max(1, int(os.getenv("DRU_BATCH_MAX_WAIT_MS", str(default_cfg.batch_max_wait_ms)))),
        batch_max_queue_size=max(1, int(os.getenv("DRU_BATCH_MAX_QUEUE_SIZE", str(default_cfg.batch_max_queue_size)))),
        review_db_path=review_db,
        vlm_api_base=os.getenv("VLM_API_BASE", default_cfg.vlm_api_base),
        vlm_api_key=os.getenv("VLM_API_KEY", default_cfg.vlm_api_key),
        vlm_model=os.getenv("VLM_MODEL", default_cfg.vlm_model),
        vlm_timeout_s=float(os.getenv("VLM_TIMEOUT_S", str(default_cfg.vlm_timeout_s))),
        media_backend=os.getenv("DRU_MEDIA_BACKEND", default_cfg.media_backend),
        media_dir=media_dir,
        media_url_prefix=os.getenv("DRU_MEDIA_URL_PREFIX", default_cfg.media_url_prefix),
        s3_endpoint=os.getenv("S3_ENDPOINT", os.getenv("MINIO_ENDPOINT", default_cfg.s3_endpoint)),
        s3_access_key=os.getenv("S3_ACCESS_KEY", os.getenv("MINIO_ACCESS_KEY", default_cfg.s3_access_key)),
        s3_secret_key=os.getenv("S3_SECRET_KEY", os.getenv("MINIO_SECRET_KEY", default_cfg.s3_secret_key)),
        s3_bucket=os.getenv("S3_BUCKET", os.getenv("MINIO_BUCKET", default_cfg.s3_bucket)),
        s3_region=os.getenv("S3_REGION", default_cfg.s3_region),
        s3_public_url=os.getenv("S3_PUBLIC_URL", default_cfg.s3_public_url),
        s3_use_presigned_url=_env_bool("S3_USE_PRESIGNED_URL", default_cfg.s3_use_presigned_url),
    )
    _cfg = cfg
    _semaphore = asyncio.Semaphore(cfg.max_concurrency)
    _pipeline = DRUPipeline(config=cfg, backend=backend, precision=precision)  # type: ignore[arg-type]
    _media_store = create_media_store(cfg)
    _reporter = DRUReportGenerator(
        api_base=cfg.vlm_api_base,
        api_key=cfg.vlm_api_key,
        model=cfg.vlm_model,
        timeout_s=cfg.vlm_timeout_s,
    )
    _review_store = ReviewStore(cfg.review_db_path)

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

    logger.info(
        "DRU service started (backend=%s, precision=%s, device=%s, dynamic_batching=%s, media=%s, vlm=%s)",
        _pipeline.backend,
        _pipeline.precision,
        _pipeline.device,
        cfg.dynamic_batching,
        _media_store.backend_name,
        _reporter.is_vlm_configured,
    )
    yield
    if _batcher is not None:
        await _batcher.stop()
        _batcher = None
    _pipeline = None
    _semaphore = None
    _media_store = None
    _reporter = None
    _review_store = None
    _cfg = None


app = FastAPI(
    title="DRU X-Ray Bone Grading & Clinical Report Service",
    description="In-memory three-stage CV pipeline + VLM structured reporting + Human-in-the-Loop review FSM.",
    version="1.2.0",
    lifespan=lifespan,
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


@app.get("/health")
def health() -> Dict[str, Any]:
    _require_ready()
    payload: Dict[str, Any] = {
        "status": "ok",
        "backend": _pipeline.backend,  # type: ignore[union-attr]
        "precision": _pipeline.precision,  # type: ignore[union-attr]
        "device": str(_pipeline.device),  # type: ignore[union-attr]
        "max_concurrency": _cfg.max_concurrency,  # type: ignore[union-attr]
        "media_backend": _media_store.backend_name if _media_store else "none",
        "vlm_configured": _reporter.is_vlm_configured if _reporter else False,
        "dynamic_batching": _batcher.stats() if _batcher else {"enabled": False},
    }
    if _pipeline.backend == "onnx":  # type: ignore[union-attr]
        payload["providers"] = _pipeline.active_providers  # type: ignore[union-attr]
    return payload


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
