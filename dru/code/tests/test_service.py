import base64
import io
import json
import sys
from pathlib import Path
from typing import List

import httpx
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
    def __init__(self, config, backend="pytorch", precision="fp32") -> None:
        self.cfg = config
        self.backend = backend
        self.precision = precision
        self.device = "cpu"
        self.active_providers = ["CPUExecutionProvider"] if backend == "onnx" else []
        self.low_confidence_mode = False
        self.batch_called = False

    def predict(
        self, image: Image.Image, return_visuals: bool = False
    ) -> DRUPrediction:
        return self.predict_batch([image], return_visuals=return_visuals)[0]

    def predict_batch(
        self,
        images: List[Image.Image],
        max_batch_size=None,
        return_visuals: bool = False,
    ) -> List[DRUPrediction]:
        self.batch_called = len(images) > 1
        fake_b64 = base64.b64encode(_make_png_bytes(16, 16)).decode("ascii") if return_visuals else None
        results: List[DRUPrediction] = []
        for _ in images:
            if self.low_confidence_mode:
                results.append(
                    DRUPrediction(
                        bbox=[10, 10, 50, 50],
                        detection_score=0.95,
                        radius_label=1,
                        radius_probs=[0.22, 0.78],
                        ulna_label=0,
                        ulna_probs=[0.91, 0.09],
                        needs_review=True,
                        warnings=["Low radius classification confidence (0.7800 < 0.85)"],
                        timings_ms={"detection": 5.0, "segmentation": 2.0, "classification": 3.0, "total": 10.0},
                        roi_crop_b64=fake_b64,
                        mask_overlay_b64=fake_b64,
                    )
                )
            else:
                results.append(
                    DRUPrediction(
                        bbox=[10, 10, 50, 50],
                        detection_score=0.985,
                        radius_label=0,
                        radius_probs=[0.92, 0.08],
                        ulna_label=1,
                        ulna_probs=[0.11, 0.89],
                        needs_review=False,
                        warnings=[],
                        timings_ms={"detection": 5.0, "segmentation": 2.0, "classification": 3.0, "total": 10.0},
                        roi_crop_b64=fake_b64,
                        mask_overlay_b64=fake_b64,
                    )
                )
        return results


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "DRUPipeline", _FakePipeline)
    monkeypatch.setenv("DRU_MAX_FILE_SIZE_MB", "1")
    monkeypatch.setenv("DRU_MAX_BATCH_FILES", "3")
    monkeypatch.setenv("DRU_REVIEW_DB_PATH", str(tmp_path / "review_test.db"))
    monkeypatch.delenv("VLM_API_BASE", raising=False)
    monkeypatch.delenv("VLM_API_KEY", raising=False)
    monkeypatch.delenv("VLM_MODEL", raising=False)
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
    assert body["vlm_configured"] is False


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
    assert len(data["warnings"]) == 1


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


def test_predict_report_auto_approved_and_include_images(client: TestClient) -> None:
    png = _make_png_bytes()
    resp_no_img = client.post("/predict/report", files={"file": ("hi.png", png, "image/png")})
    assert resp_no_img.status_code == 200
    d1 = resp_no_img.json()
    assert d1["review_status"] == "AUTO_APPROVED"
    assert d1["report"]["report_source"] == "rule_fallback"
    assert d1["roi_crop_b64"] is None
    assert d1["mask_overlay_b64"] is None

    resp_with_img = client.post(
        "/predict/report?include_images=true",
        files={"file": ("hi2.png", png, "image/png")},
    )
    assert resp_with_img.status_code == 200
    d2 = resp_with_img.json()
    assert d2["roi_crop_b64"] is not None
    assert d2["mask_overlay_b64"] is not None


def test_review_fsm_claim_correct_and_feedback_export(client: TestClient) -> None:
    app_module._pipeline.low_confidence_mode = True
    png = _make_png_bytes()
    r_rep = client.post("/predict/report", files={"file": ("borderline.png", png, "image/png")})
    assert r_rep.status_code == 200
    case_id = r_rep.json()["case_id"]
    assert r_rep.json()["review_status"] == "PENDING_REVIEW"

    r_list = client.get("/reviews?status=PENDING_REVIEW")
    assert r_list.status_code == 200
    assert r_list.json()["total"] == 1
    assert r_list.json()["items"][0]["case_id"] == case_id

    r_claim = client.post(f"/reviews/{case_id}/claim", json={"reviewer": "dr_zhang"})
    assert r_claim.status_code == 200
    assert r_claim.json()["status"] == "IN_REVIEW"

    r_dec = client.post(
        f"/reviews/{case_id}/decision",
        json={
            "action": "CORRECT",
            "reviewer": "dr_zhang",
            "comment": "Radius epiphysis not yet fused",
            "final_radius_label": 0,
            "final_ulna_label": 0,
        },
    )
    assert r_dec.status_code == 200
    dec_body = r_dec.json()
    assert dec_body["status"] == "CORRECTED"
    assert dec_body["final_radius_label"] == 0
    assert dec_body["final_ulna_label"] == 0
    assert len(dec_body["audit_logs"]) == 3

    r_fb = client.get("/reviews/export/feedback")
    assert r_fb.status_code == 200
    assert r_fb.json()["total"] == 1
    assert r_fb.json()["items"][0]["case_id"] == case_id


def test_review_fsm_invalid_transitions_and_404(client: TestClient) -> None:
    png = _make_png_bytes()
    r_auto = client.post("/predict/report", files={"file": ("auto.png", png, "image/png")})
    auto_id = r_auto.json()["case_id"]

    # Terminal AUTO_APPROVED cannot be claimed -> 409
    assert client.post(f"/reviews/{auto_id}/claim", json={"reviewer": "dr_li"}).status_code == 409
    # Unknown case -> 404
    assert client.get("/reviews/nonexistent-id").status_code == 404

    # Cannot submit decision before claiming -> 409
    app_module._pipeline.low_confidence_mode = True
    r_pend = client.post("/predict/report", files={"file": ("pend.png", png, "image/png")})
    pend_id = r_pend.json()["case_id"]
    assert (
        client.post(
            f"/reviews/{pend_id}/decision",
            json={"action": "APPROVE", "reviewer": "dr_li"},
        ).status_code
        == 409
    )


def test_vlm_client_success_and_graceful_fallback(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(app_module, "DRUPipeline", _FakePipeline)
    monkeypatch.setenv("DRU_REVIEW_DB_PATH", str(tmp_path / "vlm_test.db"))
    monkeypatch.setenv("VLM_API_BASE", "https://mock-vlm.local/v1")
    monkeypatch.setenv("VLM_API_KEY", "sk-test")
    monkeypatch.setenv("VLM_MODEL", "qwen-vl-max")

    class _MockOkResp:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            payload = {
                "findings": {
                    "radius_finding": "Distal radius epiphysis visible without fusion.",
                    "ulna_finding": "Distal ulna shows mature fusion.",
                    "segmentation_quality": "Clear mask boundaries.",
                },
                "dru_assessment": {
                    "radius_stage": "R0",
                    "ulna_stage": "U1",
                    "maturity_summary": "Atypical R0/U1 pattern.",
                },
                "confidence_analysis": "High confidence CV output.",
                "clinical_suggestions": ["Correlate with clinical history."],
            }
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    with TestClient(app_module.app) as c:
        monkeypatch.setattr(httpx, "post", lambda *a, **kw: _MockOkResp())
        png = _make_png_bytes()
        r1 = c.post("/predict/report", files={"file": ("vlm_ok.png", png, "image/png")})
        assert r1.status_code == 200
        assert r1.json()["report"]["report_source"] == "vlm"
        assert r1.json()["report"]["vlm_model"] == "qwen-vl-max"

        def _fail_post(*a, **kw):
            raise httpx.ConnectError("mock network down")

        monkeypatch.setattr(httpx, "post", _fail_post)
        r2 = c.post("/predict/report", files={"file": ("vlm_fail.png", png, "image/png")})
        assert r2.status_code == 200
        assert r2.json()["report"]["report_source"] == "rule_fallback"
