import base64
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Union

import boto3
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
        self.sleep_s = 0.0

    def predict(
        self, image: Image.Image, return_visuals: bool = False
    ) -> DRUPrediction:
        return self.predict_batch([image], return_visuals=return_visuals)[0]

    def predict_batch(
        self,
        images: List[Image.Image],
        max_batch_size=None,
        return_visuals: Union[bool, List[bool]] = False,
    ) -> List[DRUPrediction]:
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        self.batch_called = len(images) > 1
        flags = (
            [return_visuals] * len(images)
            if isinstance(return_visuals, bool)
            else [bool(v) for v in return_visuals]
        )
        results: List[DRUPrediction] = []
        for need_vis in flags:
            fake_b64 = (
                base64.b64encode(_make_png_bytes(16, 16)).decode("ascii")
                if need_vis
                else None
            )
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

    def predict_staged(self, image: Image.Image, on_stage=None):
        pred = self.predict(image, return_visuals=True)
        if on_stage is not None:
            on_stage(
                "DETECTING",
                {
                    "bbox": pred.bbox,
                    "detection_score": pred.detection_score,
                    "image_size": list(image.size),
                    "roi_size": [40, 40],
                    "detection_ms": 5.0,
                },
            )
        contours = {
            "ulna": [[[10, 10], [30, 10], [30, 30]]],
            "radius": [[[5, 5], [20, 5], [20, 20]]],
        }
        if on_stage is not None:
            on_stage(
                "SEGMENTING",
                {
                    "ulna_has_mask": True,
                    "radius_has_mask": True,
                    "contours": contours,
                    "segmentation_ms": 2.0,
                },
            )
            on_stage(
                "CLASSIFYING",
                {
                    "radius_label": pred.radius_label,
                    "radius_probs": pred.radius_probs,
                    "ulna_label": pred.ulna_label,
                    "ulna_probs": pred.ulna_probs,
                    "needs_review": pred.needs_review,
                    "warnings": pred.warnings,
                    "classification_ms": 3.0,
                },
            )
        png = _make_png_bytes(40, 40)
        return pred, {
            "roi_png": png,
            "ulna_mask_png": png,
            "radius_mask_png": png,
            "overlay_png": png,
            "contours": contours,
            "image_meta": {
                "image_size": list(image.size),
                "roi_size": [40, 40],
                "bbox": pred.bbox,
            },
        }


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "DRUPipeline", _FakePipeline)
    monkeypatch.setenv("DRU_MAX_FILE_SIZE_MB", "1")
    monkeypatch.setenv("DRU_MAX_BATCH_FILES", "3")
    monkeypatch.setenv("DRU_REVIEW_DB_PATH", str(tmp_path / "review_test.db"))
    monkeypatch.setenv("DRU_MEDIA_DIR", str(tmp_path / "media"))
    for key in (
        "VLM_API_BASE",
        "VLM_API_KEY",
        "VLM_MODEL",
        "S3_ENDPOINT",
        "MINIO_ENDPOINT",
        "S3_ACCESS_KEY",
        "MINIO_ACCESS_KEY",
        "S3_SECRET_KEY",
        "MINIO_SECRET_KEY",
        "S3_PUBLIC_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DRU_MEDIA_BACKEND", "auto")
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


def test_dynamic_batcher_aggregates_concurrent_requests(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(app_module, "DRUPipeline", _FakePipeline)
    monkeypatch.setenv("DRU_REVIEW_DB_PATH", str(tmp_path / "batch_agg.db"))
    monkeypatch.setenv("DRU_MEDIA_DIR", str(tmp_path / "media_agg"))
    monkeypatch.setenv("DRU_DYNAMIC_BATCHING", "true")
    monkeypatch.setenv("DRU_BATCH_MAX_SIZE", "4")
    monkeypatch.setenv("DRU_BATCH_MAX_WAIT_MS", "80")
    monkeypatch.delenv("S3_ENDPOINT", raising=False)
    monkeypatch.delenv("MINIO_ENDPOINT", raising=False)

    png = _make_png_bytes()
    with TestClient(app_module.app) as c:
        app_module._pipeline.sleep_s = 0.03

        def _call(idx: int):
            return c.post("/predict", files={"file": (f"img_{idx}.png", png, "image/png")})

        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(_call, range(4)))

        assert all(r.status_code == 200 for r in responses)
        health = c.get("/health").json()
        stats = health["dynamic_batching"]
        assert stats["enabled"] is True
        assert stats["total_requests"] == 4
        assert stats["total_batches"] < 4
        assert stats["avg_batch_size"] > 1.0


def test_dynamic_batcher_queue_full_503(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(app_module, "DRUPipeline", _FakePipeline)
    monkeypatch.setenv("DRU_REVIEW_DB_PATH", str(tmp_path / "batch_503.db"))
    monkeypatch.setenv("DRU_MEDIA_DIR", str(tmp_path / "media_503"))
    monkeypatch.setenv("DRU_DYNAMIC_BATCHING", "true")
    monkeypatch.setenv("DRU_BATCH_MAX_SIZE", "1")
    monkeypatch.setenv("DRU_BATCH_MAX_WAIT_MS", "5")
    monkeypatch.setenv("DRU_BATCH_MAX_QUEUE_SIZE", "1")
    monkeypatch.delenv("S3_ENDPOINT", raising=False)
    monkeypatch.delenv("MINIO_ENDPOINT", raising=False)

    png = _make_png_bytes()
    with TestClient(app_module.app) as c:
        app_module._pipeline.sleep_s = 0.15

        def _call(idx: int):
            return c.post("/predict", files={"file": (f"q_{idx}.png", png, "image/png")})

        with ThreadPoolExecutor(max_workers=5) as pool:
            responses = list(pool.map(_call, range(5)))

        statuses = [r.status_code for r in responses]
        assert 503 in statuses
        rejected_resp = next(r for r in responses if r.status_code == 503)
        assert rejected_resp.headers.get("Retry-After") == "1"
        health = c.get("/health").json()
        assert health["dynamic_batching"]["rejected_count"] >= 1


def test_dynamic_batcher_timeout_504_does_not_break_service(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(app_module, "DRUPipeline", _FakePipeline)
    monkeypatch.setenv("DRU_REVIEW_DB_PATH", str(tmp_path / "batch_504.db"))
    monkeypatch.setenv("DRU_MEDIA_DIR", str(tmp_path / "media_504"))
    monkeypatch.setenv("DRU_DYNAMIC_BATCHING", "true")
    monkeypatch.setenv("DRU_INFERENCE_TIMEOUT_S", "0.08")
    monkeypatch.setenv("DRU_BATCH_MAX_WAIT_MS", "10")
    monkeypatch.delenv("S3_ENDPOINT", raising=False)
    monkeypatch.delenv("MINIO_ENDPOINT", raising=False)

    png = _make_png_bytes()
    with TestClient(app_module.app) as c:
        app_module._pipeline.sleep_s = 0.25
        r_timeout = c.post("/predict", files={"file": ("slow.png", png, "image/png")})
        assert r_timeout.status_code == 504

        app_module._pipeline.sleep_s = 0.0
        time.sleep(0.3)
        r_ok = c.post("/predict", files={"file": ("fast.png", png, "image/png")})
        assert r_ok.status_code == 200


def test_media_local_static_decoupling_and_review_urls(client: TestClient) -> None:
    png = _make_png_bytes()
    resp = client.post("/predict/report", files={"file": ("media_case.png", png, "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    case_id = body["case_id"]
    roi_url = body["roi_image_url"]
    overlay_url = body["overlay_image_url"]

    assert roi_url == f"/media/{case_id}/roi.png"
    assert overlay_url == f"/media/{case_id}/overlay.png"
    assert body["roi_crop_b64"] is None
    assert body["mask_overlay_b64"] is None

    r_roi = client.get(roi_url)
    assert r_roi.status_code == 200
    assert r_roi.headers["content-type"].startswith("image/png")
    assert r_roi.content.startswith(b"\x89PNG")

    r_ov = client.get(overlay_url)
    assert r_ov.status_code == 200
    assert r_ov.headers["content-type"].startswith("image/png")

    r_case = client.get(f"/reviews/{case_id}")
    assert r_case.status_code == 200
    assert r_case.json()["roi_image_url"] == roi_url
    assert r_case.json()["overlay_image_url"] == overlay_url


def test_media_s3_store_with_mock_boto3(monkeypatch, tmp_path) -> None:
    uploaded = []

    class _FakeS3Client:
        def head_bucket(self, Bucket):
            return {}

        def put_object(self, Bucket, Key, Body, ContentType):
            uploaded.append(
                {
                    "bucket": Bucket,
                    "key": Key,
                    "size": len(Body),
                    "content_type": ContentType,
                }
            )

        def generate_presigned_url(self, ClientMethod, Params, ExpiresIn):
            return f"https://minio.local:9000/{Params['Bucket']}/{Params['Key']}?sig=mock"

    monkeypatch.setattr(boto3, "client", lambda *a, **kw: _FakeS3Client())
    monkeypatch.setattr(app_module, "DRUPipeline", _FakePipeline)
    monkeypatch.setenv("DRU_REVIEW_DB_PATH", str(tmp_path / "s3_test.db"))
    monkeypatch.setenv("S3_ENDPOINT", "http://127.0.0.1:9000")
    monkeypatch.setenv("S3_ACCESS_KEY", "minioadmin")
    monkeypatch.setenv("S3_SECRET_KEY", "minioadmin")
    monkeypatch.setenv("S3_BUCKET", "dru-test-bucket")

    png = _make_png_bytes()
    with TestClient(app_module.app) as c:
        health = c.get("/health").json()
        assert health["media_backend"] == "s3"

        resp = c.post("/predict/report", files={"file": ("s3_case.png", png, "image/png")})
        assert resp.status_code == 200
        body = resp.json()
        case_id = body["case_id"]
        assert len(uploaded) == 2
        assert uploaded[0]["bucket"] == "dru-test-bucket"
        assert uploaded[0]["key"] == f"cases/{case_id}/roi.png"
        assert uploaded[1]["key"] == f"cases/{case_id}/overlay.png"
        assert body["roi_image_url"].startswith("https://minio.local:9000/dru-test-bucket/cases/")
        assert c.get(f"/reviews/{case_id}").json()["overlay_image_url"] == body["overlay_image_url"]


def _parse_sse_events(raw_text: str) -> List[dict]:
    events: List[dict] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip() or block.lstrip().startswith(":"):
            continue
        ev_id = None
        ev_name = None
        data_line = None
        for line in block.splitlines():
            if line.startswith("id: "):
                ev_id = line[4:].strip()
            elif line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                data_line = line[6:].strip()
        if data_line:
            parsed = json.loads(data_line)
            parsed["_sse_id"] = ev_id
            parsed["_sse_event"] = ev_name
            events.append(parsed)
    return events


def test_async_task_sse_full_flow_and_last_event_id_replay(client) -> None:
    png = _make_png_bytes(80, 80)
    resp = client.post(
        "/tasks/analyze",
        files={"file": ("async_wrist.png", png, "image/png")},
    )
    assert resp.status_code == 202
    enqueue_body = resp.json()
    task_id = enqueue_body["task_id"]
    case_id = enqueue_body["case_id"]
    assert enqueue_body["status"] == "QUEUED"

    with client.stream("GET", f"/tasks/{task_id}/events") as sse_resp:
        assert sse_resp.status_code == 200
        assert sse_resp.headers["content-type"].startswith("text/event-stream")
        raw_sse = "".join(sse_resp.iter_text())

    events = _parse_sse_events(raw_sse)
    stages = [e["stage"] for e in events]
    assert stages == [
        "QUEUED",
        "DETECTING",
        "SEGMENTING",
        "CLASSIFYING",
        "REPORTING",
        "COMPLETED",
    ]
    assert events[-1]["progress"] == 100

    # Replay from Last-Event-ID of SEGMENTING (index 2) -> only CLASSIFYING, REPORTING, COMPLETED
    seg_id = events[2]["_sse_id"]
    with client.stream(
        "GET",
        f"/tasks/{task_id}/events",
        headers={"Last-Event-ID": str(seg_id)},
    ) as replay_resp:
        assert replay_resp.status_code == 200
        replay_events = _parse_sse_events("".join(replay_resp.iter_text()))
    assert [e["stage"] for e in replay_events] == ["CLASSIFYING", "REPORTING", "COMPLETED"]

    # Verify decoupled 5-layer media URLs + contours in ReviewStore
    case_resp = client.get(f"/reviews/{case_id}")
    assert case_resp.status_code == 200
    case = case_resp.json()
    assert case["contours"]["ulna"]
    assert case["image_meta"]["roi_size"] == [40, 40]
    for url_key in (
        "original_image_url",
        "roi_image_url",
        "ulna_mask_url",
        "radius_mask_url",
        "overlay_image_url",
    ):
        url = case[url_key]
        assert url is not None
        img_resp = client.get(url)
        assert img_resp.status_code == 200
        assert img_resp.content.startswith(b"\x89PNG")


def test_async_task_retry_and_dlq_on_failure(monkeypatch, tmp_path) -> None:
    class _FailingPipeline(_FakePipeline):
        def predict_staged(self, image: Image.Image, on_stage=None):
            raise RuntimeError("simulated GPU OOM")

    monkeypatch.setattr(app_module, "DRUPipeline", _FailingPipeline)
    monkeypatch.setenv("DRU_REVIEW_DB_PATH", str(tmp_path / "dlq_test.db"))
    monkeypatch.setenv("DRU_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("DRU_TASK_MAX_RETRIES", "2")
    monkeypatch.setenv("DRU_QUEUE_BACKEND", "memory")

    png = _make_png_bytes()
    with TestClient(app_module.app) as c:
        r = c.post("/tasks/analyze", files={"file": ("bad.png", png, "image/png")})
        assert r.status_code == 202
        task_id = r.json()["task_id"]

        with c.stream("GET", f"/tasks/{task_id}/events") as sse_resp:
            events = _parse_sse_events("".join(sse_resp.iter_text()))

        assert events[-1]["stage"] == "FAILED"
        assert events[-1]["payload"]["dlq"] is True
        snap = c.get(f"/tasks/{task_id}").json()
        assert snap["attempt"] == 2
        assert "simulated GPU OOM" in snap["error"]
        health = c.get("/health").json()
        assert health["queue_stats"]["dlq_length"] == 1


def test_gateway_mode_without_models(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("DRU_LOAD_MODELS", "false")
    monkeypatch.setenv("DRU_WORKER_MODE", "external")
    monkeypatch.setenv("DRU_QUEUE_BACKEND", "memory")
    monkeypatch.setenv("DRU_REVIEW_DB_PATH", str(tmp_path / "gw.db"))
    monkeypatch.setenv("DRU_MEDIA_DIR", str(tmp_path / "media"))

    png = _make_png_bytes()
    with TestClient(app_module.app) as c:
        health = c.get("/health").json()
        assert health["status"] == "ok"
        assert health["models_loaded"] is False
        assert health["backend"] == "gateway"

        r_async = c.post("/tasks/analyze", files={"file": ("gw.png", png, "image/png")})
        assert r_async.status_code == 202

        r_sync = c.post("/predict", files={"file": ("gw.png", png, "image/png")})
        assert r_sync.status_code == 503


def test_workbench_static_serving(monkeypatch, tmp_path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<html><body>DRU Workbench</body></html>", encoding="utf-8")

    monkeypatch.setattr(app_module, "DRUPipeline", _FakePipeline)
    monkeypatch.setenv("DRU_FRONTEND_DIST", str(dist_dir))
    monkeypatch.setenv("DRU_REVIEW_DB_PATH", str(tmp_path / "wb.db"))
    monkeypatch.setenv("DRU_MEDIA_DIR", str(tmp_path / "media"))

    with TestClient(app_module.app) as c:
        r = c.get("/workbench")
        assert r.status_code == 200
        assert "DRU Workbench" in r.text


def test_redis_stream_broker_contract_with_fake_redis() -> None:
    import asyncio
    from service.task_queue import RedisStreamBroker

    class _FakeAsyncRedis:
        def __init__(self) -> None:
            self.hashes = {}
            self.lists = {}
            self.streams = {}
            self.groups = set()
            self.acked = []
            self._seq = 0

        async def xgroup_create(self, name, groupname, id="0", mkstream=False):
            self.groups.add((name, groupname))

        async def hset(self, key, mapping):
            self.hashes.setdefault(key, {}).update({k: str(v) for k, v in mapping.items()})

        async def hget(self, key, field):
            return self.hashes.get(key, {}).get(field)

        async def hgetall(self, key):
            return dict(self.hashes.get(key, {}))

        async def expire(self, key, ttl):
            return True

        async def lpush(self, key, val):
            self.lists.setdefault(key, []).insert(0, val)

        async def ltrim(self, key, start, end):
            self.lists[key] = self.lists.get(key, [])[start : end + 1]

        async def lrange(self, key, start, end):
            return self.lists.get(key, [])[start : end + 1]

        async def xadd(self, key, fields):
            self._seq += 1
            entry_id = f"{self._seq}-0"
            self.streams.setdefault(key, []).append((entry_id, {k: str(v) for k, v in fields.items()}))
            return entry_id

        async def xautoclaim(self, *args, **kwargs):
            return ("0-0", [], [])

        async def xreadgroup(self, groupname, consumername, streams, count=1, block=500):
            key = next(iter(streams.keys()))
            entries = self.streams.get(key, [])
            if not entries:
                return []
            return [(key, [entries.pop(0)])]

        async def xack(self, key, groupname, entry_id):
            self.acked.append((key, groupname, entry_id))

        async def xread(self, streams, count=50, block=1000):
            key, cursor = next(iter(streams.items()))
            cursor_num = 0 if cursor == "0-0" else int(str(cursor).split("-")[0])
            out = [
                (eid, fields)
                for eid, fields in self.streams.get(key, [])
                if int(eid.split("-")[0]) > cursor_num
            ]
            return [(key, out)] if out else []

        async def xlen(self, key):
            return len(self.streams.get(key, []))

        async def aclose(self):
            return None

    async def _run() -> None:
        fake = _FakeAsyncRedis()
        broker = RedisStreamBroker("redis://fake:6379/0", redis_client=fake)
        await broker.start()
        assert ("dru:tasks:stream", "dru-workers") in fake.groups

        snap = await broker.enqueue("t1", "c1", "wrist.png", "/media/c1/original.png")
        assert snap["status"] == "QUEUED"

        msg = await broker.consume("worker-1", block_ms=10)
        assert msg is not None
        assert msg.task_id == "t1"

        await broker.publish_event("t1", "DETECTING", "ok", payload={"detection_score": 0.99})
        await broker.publish_event("t1", "COMPLETED", "done", result={"case_id": "c1"})
        await broker.ack(msg.stream_id)
        assert len(fake.acked) == 1

        seen = []
        async for ev in broker.subscribe_events("t1"):
            if ev is not None:
                seen.append(ev.stage)
        assert seen == ["QUEUED", "DETECTING", "COMPLETED"]

        stats = await broker.stats()
        assert stats["backend"] == "redis"

    asyncio.run(_run())
