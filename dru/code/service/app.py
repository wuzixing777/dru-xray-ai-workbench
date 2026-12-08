import asyncio
import io
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from .config import PipelineConfig
from .pipeline import DRUPipeline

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cfg, _pipeline, _semaphore
    backend = os.getenv("DRU_BACKEND", "pytorch").lower()
    device = os.getenv("DRU_DEVICE", "cuda:0")
    cfg = PipelineConfig(
        device=device,
        max_concurrency=max(1, int(os.getenv("DRU_MAX_CONCURRENCY", "1"))),
        inference_timeout_s=float(os.getenv("DRU_INFERENCE_TIMEOUT_S", "30.0")),
        max_file_size_mb=max(1, int(os.getenv("DRU_MAX_FILE_SIZE_MB", "10"))),
        max_batch_files=max(1, int(os.getenv("DRU_MAX_BATCH_FILES", "16"))),
        max_batch_size=max(1, int(os.getenv("DRU_MAX_BATCH_SIZE", "8"))),
    )
    _cfg = cfg
    _semaphore = asyncio.Semaphore(cfg.max_concurrency)
    _pipeline = DRUPipeline(config=cfg, backend=backend)  # type: ignore[arg-type]
    logger.info(
        "DRU service started (backend=%s, device=%s, max_concurrency=%d, providers=%s)",
        _pipeline.backend,
        _pipeline.device,
        cfg.max_concurrency,
        _pipeline.active_providers,
    )
    yield
    _pipeline = None
    _semaphore = None
    _cfg = None


app = FastAPI(
    title="DRU X-Ray Bone Grading Service",
    description="In-memory three-stage inference pipeline (Faster R-CNN -> NestedUNet -> FeatureFusion).",
    version="1.1.0",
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


@app.get("/health")
def health() -> Dict[str, Any]:
    _require_ready()
    payload: Dict[str, Any] = {
        "status": "ok",
        "backend": _pipeline.backend,  # type: ignore[union-attr]
        "device": str(_pipeline.device),  # type: ignore[union-attr]
        "max_concurrency": _cfg.max_concurrency,  # type: ignore[union-attr]
    }
    if _pipeline.backend == "onnx":  # type: ignore[union-attr]
        payload["providers"] = _pipeline.active_providers  # type: ignore[union-attr]
    return payload


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    _require_ready()
    max_bytes = _cfg.max_file_size_mb * 1024 * 1024  # type: ignore[union-attr]
    img = await _read_and_validate_image(file, max_bytes)

    try:
        async with _semaphore:  # type: ignore[union-attr]
            result = await asyncio.wait_for(
                run_in_threadpool(_pipeline.predict, img),  # type: ignore[union-attr]
                timeout=_cfg.inference_timeout_s,  # type: ignore[union-attr]
            )
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Inference timed out") from exc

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
