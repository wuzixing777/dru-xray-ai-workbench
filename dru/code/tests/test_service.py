import io
import sys
from pathlib import Path
from typing import List

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import service.app as app_module  # noqa: E402
from service.pipeline import DRUPrediction  # noqa: E402


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(128, 128, 128)).save(buf, format="PNG")
    return buf.getvalue()


class _FakePipeline:
    def __init__(self, config, backend="pytorch") -> None:
        self.cfg = config
        self.backend = backend
        self.device = "cpu"
        self.active_providers = ["CPUExecutionProvider"] if backend == "onnx" else []
        self.low_confidence_mode = False
        self.batch_called = False

    def predict(self, image: Image.Image) -> DRUPrediction:
        return self.predict_batch([image])[0]

    def predict_batch(self, images: List[Image.Image], max_batch_size=None) -> List[DRUPrediction]:
        self.batch_called = len(images) > 1
        results: List[DRUPrediction] = []
        for _ in images:
            if self.low_confidence_mode:
                results.append(
                    DRUPrediction(
                        bbox=[10, 10, 50, 50],
                        detection_score=0.72,
                        radius_label=1,
                        radius_probs=[0.42, 0.58],
                        ulna_label=-1,
                        ulna_probs=[0.0, 0.0],
                        needs_review=True,
                        warnings=[
                            "Low detection confidence (0.7200 < 0.9)",
                            "Low radius classification confidence (0.5800 < 0.7)",
                            "Ulna segmentation mask is empty",
                        ],
                        timings_ms={"detection": 5.0, "segmentation": 2.0, "classification": 3.0, "total": 10.0},
                    )
                )
            else:
                results.append(
                    DRUPrediction(
                        bbox=[10, 10, 50, 50],
                        detection_score=0.985,
                        radius_label=0,
                        radius_probs=[0.91, 0.09],
                        ulna_label=1,
                        ulna_probs=[0.12, 0.88],
                        needs_review=False,
                        warnings=[],
                        timings_ms={"detection": 5.0, "segmentation": 2.0, "classification": 3.0, "total": 10.0},
                    )
                )
        return results


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "DRUPipeline", _FakePipeline)
    monkeypatch.setenv("DRU_MAX_FILE_SIZE_MB", "1")
    monkeypatch.setenv("DRU_MAX_BATCH_FILES", "3")
    with TestClient(app_module.app) as c:
        yield c


def test_health_and_request_id(client: TestClient) -> None:
    resp = client.get("/health", headers={"X-Request-ID": "req-test-123"})
    assert resp.status_code == 200
    assert resp.headers.get("X-Request-ID") == "req-test-123"
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend"] == "pytorch"
    assert body["max_concurrency"] == 1


def test_predict_valid_png(client: TestClient) -> None:
    png = _make_png_bytes()
    resp = client.post("/predict", files={"file": ("wrist.png", png, "image/png")})
    assert resp.status_code == 200
    assert "X-Request-ID" in resp.headers
    data = resp.json()
    assert data["filename"] == "wrist.png"
    assert data["bbox"] == [10, 10, 50, 50]
    assert data["radius_label"] == 0
    assert data["ulna_label"] == 1
    assert data["needs_review"] is False
    assert data["warnings"] == []
    assert "total" in data["timings_ms"]


def test_predict_low_confidence_warnings(client: TestClient) -> None:
    app_module._pipeline.low_confidence_mode = True
    png = _make_png_bytes()
    resp = client.post("/predict", files={"file": ("uncertain.png", png, "image/png")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["needs_review"] is True
    assert len(data["warnings"]) == 3


def test_predict_invalid_mime_415(client: TestClient) -> None:
    resp = client.post("/predict", files={"file": ("note.txt", b"hello", "text/plain")})
    assert resp.status_code == 415


def test_predict_corrupt_image_400(client: TestClient) -> None:
    resp = client.post("/predict", files={"file": ("bad.png", b"not-an-image", "image/png")})
    assert resp.status_code == 400


def test_predict_oversized_413(client: TestClient) -> None:
    oversized = b"x" * (1024 * 1024 + 128)
    resp = client.post("/predict", files={"file": ("huge.png", oversized, "image/png")})
    assert resp.status_code == 413


def test_predict_batch_valid(client: TestClient) -> None:
    png = _make_png_bytes()
    files = [
        ("files", ("a.png", png, "image/png")),
        ("files", ("b.png", png, "image/png")),
        ("files", ("c.png", png, "image/png")),
    ]
    resp = client.post("/predict/batch", files=files)
    assert resp.status_code == 200
    items = resp.json()
    assert len(items) == 3
    assert [it["filename"] for it in items] == ["a.png", "b.png", "c.png"]
    assert app_module._pipeline.batch_called is True


def test_predict_batch_exceeds_limit_400(client: TestClient) -> None:
    png = _make_png_bytes()
    files = [("files", (f"{i}.png", png, "image/png")) for i in range(4)]
    resp = client.post("/predict/batch", files=files)
    assert resp.status_code == 400
