import io
import os
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from .config import PipelineConfig
from .pipeline import DRUPipeline

_pipeline: Optional[DRUPipeline] = None


class PredictResponse(BaseModel):
    filename: str
    bbox: List[int]
    detection_score: float
    radius_label: int
    radius_probs: List[float]
    ulna_label: int
    ulna_probs: List[float]
    timings_ms: Dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    backend = os.getenv("DRU_BACKEND", "pytorch").lower()
    device = os.getenv("DRU_DEVICE", "cuda:0")
    cfg = PipelineConfig(device=device)
    _pipeline = DRUPipeline(config=cfg, backend=backend)  # type: ignore[arg-type]
    yield
    _pipeline = None


app = FastAPI(
    title="DRU X-Ray Bone Grading Service",
    description="In-memory three-stage inference pipeline (Faster R-CNN -> NestedUNet -> Swin-B).",
    version="1.0.0",
    lifespan=lifespan,
)


def _decode_image(raw: bytes, filename: str) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid image file '{filename}': {exc}"
        ) from exc


@app.get("/health")
def health() -> Dict[str, str]:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return {
        "status": "ok",
        "backend": _pipeline.backend,
        "device": str(_pipeline.device),
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    raw = await file.read()
    img = _decode_image(raw, file.filename or "upload")
    result = _pipeline.predict(img)
    return PredictResponse(filename=file.filename or "upload", **result.to_dict())


@app.post("/predict/batch", response_model=List[PredictResponse])
async def predict_batch(files: List[UploadFile] = File(...)) -> List[PredictResponse]:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    responses: List[PredictResponse] = []
    for f in files:
        raw = await f.read()
        img = _decode_image(raw, f.filename or "upload")
        result = _pipeline.predict(img)
        responses.append(PredictResponse(filename=f.filename or "upload", **result.to_dict()))
    return responses
