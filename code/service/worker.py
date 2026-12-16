import asyncio
import io
import logging
import os
import signal
import socket
import uuid
from typing import TYPE_CHECKING, Any, Dict, Optional

from fastapi.concurrency import run_in_threadpool
from PIL import Image

from .config import PipelineConfig
from .media_store import MediaStore, b64_to_png_bytes, create_media_store
from .review_store import ReviewStore
from .task_queue import TaskBroker, TaskMessage, TaskStatus, create_task_broker
from .vlm_reporter import DRUReportGenerator

if TYPE_CHECKING:
    from .pipeline import DRUPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("dru.worker")

_STAGE_MESSAGES = {
    TaskStatus.DETECTING.value: "Stage 1/4: Faster R-CNN 完成 DRU 腕部 ROI 定位",
    TaskStatus.SEGMENTING.value: "Stage 2/4: NestedUNet 完成尺骨/桡骨分割与矢量轮廓提取",
    TaskStatus.CLASSIFYING.value: "Stage 3/4: Swin-B 完成 R/U 双骨成熟度分级与置信度评估",
}


class AsyncAnalysisWorker:
    """Consumes DRU analysis tasks from TaskBroker and publishes staged SSE events."""

    def __init__(
        self,
        broker: TaskBroker,
        pipeline: "DRUPipeline",
        media_store: MediaStore,
        reporter: DRUReportGenerator,
        review_store: ReviewStore,
        semaphore: Optional[asyncio.Semaphore] = None,
        max_retries: int = 3,
        consumer_name: Optional[str] = None,
    ) -> None:
        self.broker = broker
        self.pipeline = pipeline
        self.media_store = media_store
        self.reporter = reporter
        self.review_store = review_store
        self.semaphore = semaphore or asyncio.Semaphore(1)
        self.max_retries = max(1, int(max_retries))
        self.consumer_name = consumer_name or f"{socket.gethostname()}-{os.getpid()}"
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop())
        logger.info(
            "AsyncAnalysisWorker started (broker=%s, consumer=%s)",
            self.broker.backend_name,
            self.consumer_name,
        )

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("AsyncAnalysisWorker stopped")

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                msg = await self.broker.consume(self.consumer_name, block_ms=500)
                if msg is None:
                    continue
                await self._process_message(msg)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unexpected error in worker loop; retrying in 1s")
                await asyncio.sleep(1.0)

    def _run_cv_staged(
        self, img: Image.Image, loop: asyncio.AbstractEventLoop, task_id: str
    ):
        def _on_stage(stage: str, payload: Dict[str, Any]) -> None:
            msg = _STAGE_MESSAGES.get(stage, stage)
            fut = asyncio.run_coroutine_threadsafe(
                self.broker.publish_event(task_id, stage, msg, payload=payload),
                loop,
            )
            fut.result(timeout=5.0)

        if hasattr(self.pipeline, "predict_staged"):
            return self.pipeline.predict_staged(img, on_stage=_on_stage)

        # Compatibility fallback for simplified mock pipelines in unit tests
        pred = self.pipeline.predict(img, return_visuals=True)
        _on_stage(
            TaskStatus.DETECTING.value,
            {
                "bbox": pred.bbox,
                "detection_score": pred.detection_score,
                "image_size": list(img.size),
                "roi_size": [
                    max(1, pred.bbox[2] - pred.bbox[0]),
                    max(1, pred.bbox[3] - pred.bbox[1]),
                ],
                "detection_ms": pred.timings_ms.get("detection", 0.0),
            },
        )
        contours = {"ulna": [], "radius": []}
        _on_stage(
            TaskStatus.SEGMENTING.value,
            {
                "ulna_has_mask": pred.ulna_label != -1,
                "radius_has_mask": pred.radius_label != -1,
                "contours": contours,
                "segmentation_ms": pred.timings_ms.get("segmentation", 0.0),
            },
        )
        _on_stage(
            TaskStatus.CLASSIFYING.value,
            {
                "radius_label": pred.radius_label,
                "radius_probs": pred.radius_probs,
                "ulna_label": pred.ulna_label,
                "ulna_probs": pred.ulna_probs,
                "needs_review": pred.needs_review,
                "warnings": pred.warnings,
                "classification_ms": pred.timings_ms.get("classification", 0.0),
            },
        )
        artifacts: Dict[str, Any] = {
            "roi_png": b64_to_png_bytes(pred.roi_crop_b64) if pred.roi_crop_b64 else None,
            "ulna_mask_png": None,
            "radius_mask_png": None,
            "overlay_png": (
                b64_to_png_bytes(pred.mask_overlay_b64) if pred.mask_overlay_b64 else None
            ),
            "contours": contours,
            "image_meta": {
                "image_size": list(img.size),
                "roi_size": [
                    max(1, pred.bbox[2] - pred.bbox[0]),
                    max(1, pred.bbox[3] - pred.bbox[1]),
                ],
                "bbox": pred.bbox,
            },
        }
        return pred, artifacts

    async def _process_message(self, msg: TaskMessage) -> None:
        loop = asyncio.get_running_loop()
        try:
            raw_bytes = await run_in_threadpool(
                self.media_store.load_bytes, msg.case_id, "original"
            )
            img = Image.open(io.BytesIO(raw_bytes))
            img.load()

            async with self.semaphore:
                if msg.is_reeval and msg.manual_bbox:
                    img_w, img_h = img.size
                    x1, y1, x2, y2 = msg.manual_bbox
                    await self.broker.publish_event(
                        msg.task_id,
                        TaskStatus.DETECTING.value,
                        "Stage 1/4: 使用手动微调 ROI 框进行局部重评",
                        payload={
                            "bbox": msg.manual_bbox,
                            "detection_score": 1.0,
                            "image_size": [img_w, img_h],
                            "roi_size": [max(1, x2 - x1), max(1, y2 - y1)],
                            "detection_ms": 0.0,
                        },
                    )
                    pred, artifacts = await run_in_threadpool(
                        self.pipeline.predict_from_bbox, img, msg.manual_bbox
                    )
                    contours = artifacts.get("contours") or {"ulna": [], "radius": []}
                    await self.broker.publish_event(
                        msg.task_id,
                        TaskStatus.SEGMENTING.value,
                        _STAGE_MESSAGES[TaskStatus.SEGMENTING.value],
                        payload={
                            "ulna_has_mask": pred.ulna_label != -1,
                            "radius_has_mask": pred.radius_label != -1,
                            "contours": contours,
                            "segmentation_ms": pred.timings_ms.get("segmentation", 0.0),
                        },
                    )
                    await self.broker.publish_event(
                        msg.task_id,
                        TaskStatus.CLASSIFYING.value,
                        _STAGE_MESSAGES[TaskStatus.CLASSIFYING.value],
                        payload={
                            "radius_label": pred.radius_label,
                            "radius_probs": pred.radius_probs,
                            "ulna_label": pred.ulna_label,
                            "ulna_probs": pred.ulna_probs,
                            "needs_review": pred.needs_review,
                            "warnings": pred.warnings,
                            "classification_ms": pred.timings_ms.get("classification", 0.0),
                        },
                    )
                else:
                    pred, artifacts = await run_in_threadpool(
                        self._run_cv_staged, img, loop, msg.task_id
                    )

            def _save_optional(name: str, data: Optional[bytes]) -> Optional[str]:
                if not data:
                    return None
                return self.media_store.save_png(msg.case_id, name, data)

            rev_suffix = f"_{uuid.uuid4().hex[:8]}" if msg.is_reeval else ""
            roi_url = await run_in_threadpool(
                _save_optional, f"roi{rev_suffix}", artifacts.get("roi_png")
            )
            ulna_mask_url = await run_in_threadpool(
                _save_optional, f"ulna_mask{rev_suffix}", artifacts.get("ulna_mask_png")
            )
            radius_mask_url = await run_in_threadpool(
                _save_optional, f"radius_mask{rev_suffix}", artifacts.get("radius_mask_png")
            )
            overlay_url = await run_in_threadpool(
                _save_optional, f"overlay{rev_suffix}", artifacts.get("overlay_png")
            )

            snap = await self.broker.get_task(msg.task_id)
            original_url = snap.get("original_image_url") if snap else None

            await self.broker.publish_event(
                msg.task_id,
                TaskStatus.REPORTING.value,
                "Stage 4/4: 正在生成结构化临床辅助报告并写入复核状态机",
                payload={"vlm_configured": self.reporter.is_vlm_configured},
            )

            vlm_roi = pred.roi_crop_b64 if self.reporter.is_vlm_configured else None
            vlm_overlay = pred.mask_overlay_b64 if self.reporter.is_vlm_configured else None
            report = await run_in_threadpool(
                self.reporter.generate, pred, vlm_roi, vlm_overlay
            )

            if msg.is_reeval and msg.manual_bbox:
                case = await run_in_threadpool(
                    self.review_store.update_case_reeval,
                    msg.case_id,
                    pred,
                    report,
                    roi_url,
                    overlay_url,
                    ulna_mask_url,
                    radius_mask_url,
                    artifacts.get("contours"),
                    artifacts.get("image_meta"),
                    msg.actor or "reviewer",
                    msg.manual_bbox,
                )
            else:
                case = await run_in_threadpool(
                    self.review_store.create_case,
                    msg.filename,
                    pred,
                    report,
                    case_id=msg.case_id,
                    roi_image_url=roi_url,
                    overlay_image_url=overlay_url,
                    original_image_url=original_url,
                    ulna_mask_url=ulna_mask_url,
                    radius_mask_url=radius_mask_url,
                    contours=artifacts.get("contours"),
                    image_meta=artifacts.get("image_meta"),
                )

            result_payload = {
                "task_id": msg.task_id,
                "case_id": case["case_id"],
                "filename": msg.filename,
                "review_status": case["status"],
                "bbox": pred.bbox,
                "detection_score": pred.detection_score,
                "radius_label": pred.radius_label,
                "radius_probs": pred.radius_probs,
                "ulna_label": pred.ulna_label,
                "ulna_probs": pred.ulna_probs,
                "needs_review": pred.needs_review,
                "warnings": pred.warnings,
                "timings_ms": pred.timings_ms,
                "report": report.model_dump(),
                "original_image_url": original_url,
                "roi_image_url": roi_url,
                "ulna_mask_url": ulna_mask_url,
                "radius_mask_url": radius_mask_url,
                "overlay_image_url": overlay_url,
                "contours": artifacts.get("contours") or {"ulna": [], "radius": []},
                "image_meta": artifacts.get("image_meta") or {},
            }

            await self.broker.publish_event(
                msg.task_id,
                TaskStatus.COMPLETED.value,
                f"分析完成（状态: {case['status']}）",
                payload={"case_id": case["case_id"], "review_status": case["status"]},
                result=result_payload,
            )
            await self.broker.ack(msg.stream_id)
        except Exception as exc:
            logger.exception("Task %s failed (attempt=%d)", msg.task_id, msg.attempt)
            await self.broker.retry_or_dlq(msg, str(exc), self.max_retries)


async def run_standalone_worker() -> None:
    from .pipeline import DRUPipeline

    cfg = PipelineConfig.from_env()
    backend = os.getenv("DRU_BACKEND", "pytorch").lower()
    pipeline = DRUPipeline(config=cfg, backend=backend, precision=cfg.precision)  # type: ignore[arg-type]
    media_store = create_media_store(cfg)
    reporter = DRUReportGenerator(
        api_base=cfg.vlm_api_base,
        api_key=cfg.vlm_api_key,
        model=cfg.vlm_model,
        timeout_s=cfg.vlm_timeout_s,
    )
    review_store = ReviewStore(cfg.review_db_path)
    broker = create_task_broker(cfg)
    await broker.start()

    worker = AsyncAnalysisWorker(
        broker=broker,
        pipeline=pipeline,
        media_store=media_store,
        reporter=reporter,
        review_store=review_store,
        semaphore=asyncio.Semaphore(cfg.max_concurrency),
        max_retries=cfg.task_max_retries,
    )
    await worker.start()

    stop_fut = asyncio.Event()

    def _request_stop() -> None:
        stop_fut.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:
            pass

    try:
        await stop_fut.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await worker.stop()
        await broker.close()


if __name__ == "__main__":
    try:
        asyncio.run(run_standalone_worker())
    except KeyboardInterrupt:
        pass
