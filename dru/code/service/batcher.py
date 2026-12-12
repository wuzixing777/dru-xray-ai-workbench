import asyncio
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from fastapi.concurrency import run_in_threadpool
from PIL import Image

from .schemas import DRUPrediction

if TYPE_CHECKING:
    from .pipeline import DRUPipeline

logger = logging.getLogger("dru.batcher")


class QueueFullError(RuntimeError):
    """Raised when the dynamic micro-batcher queue reaches max capacity."""


@dataclass
class _BatchItem:
    image: Image.Image
    return_visuals: bool
    future: asyncio.Future
    enqueued_at: float


class DynamicMicroBatcher:
    """Cross-request dynamic micro-batcher aggregating single-image requests into GPU batches."""

    def __init__(
        self,
        pipeline: "DRUPipeline",
        semaphore: asyncio.Semaphore,
        max_batch_size: int = 4,
        max_wait_ms: int = 20,
        max_queue_size: int = 32,
    ) -> None:
        self._pipeline = pipeline
        self._semaphore = semaphore
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_ms = max(1, int(max_wait_ms))
        self.max_wait_s = self.max_wait_ms / 1000.0
        self.max_queue_size = max(1, int(max_queue_size))

        self._queue: Optional[asyncio.Queue[_BatchItem]] = None
        self._task: Optional[asyncio.Task] = None

        self._total_requests = 0
        self._total_batches = 0
        self._rejected_count = 0

    async def start(self) -> None:
        """Initialize bounded queue and launch background batching worker."""
        if self._task is not None and not self._task.done():
            return
        self._queue = asyncio.Queue(maxsize=self.max_queue_size)
        self._task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        """Stop background worker and cancel any pending queued futures."""
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        if self._queue is not None:
            while not self._queue.empty():
                try:
                    item = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if not item.future.done():
                    item.future.cancel()
                self._queue.task_done()
            self._queue = None

    async def submit(
        self,
        image: Image.Image,
        return_visuals: bool = False,
        timeout_s: float = 30.0,
    ) -> DRUPrediction:
        """Enqueue a single inference request and wait up to `timeout_s` for its batched result."""
        if self._queue is None:
            raise RuntimeError("DynamicMicroBatcher is not started")

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        item = _BatchItem(
            image=image,
            return_visuals=return_visuals,
            future=fut,
            enqueued_at=time.perf_counter(),
        )
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            self._rejected_count += 1
            raise QueueFullError("Inference queue is full") from exc

        try:
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError:
            fut.cancel()
            raise

    async def _worker_loop(self) -> None:
        assert self._queue is not None
        loop = asyncio.get_running_loop()
        while True:
            first = await self._queue.get()
            batch: List[_BatchItem] = [first]
            deadline = loop.time() + self.max_wait_s

            while len(batch) < self.max_batch_size:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(nxt)
                except asyncio.TimeoutError:
                    break

            for _ in batch:
                self._queue.task_done()

            active = [it for it in batch if not it.future.done()]
            if not active:
                continue

            try:
                async with self._semaphore:
                    preds = await run_in_threadpool(
                        self._pipeline.predict_batch,
                        [it.image for it in active],
                        self.max_batch_size,
                        [it.return_visuals for it in active],
                    )
            except Exception as exc:
                logger.exception("Dynamic batch inference failed for batch_size=%d", len(active))
                for it in active:
                    if not it.future.done():
                        it.future.set_exception(exc)
            else:
                self._total_requests += len(active)
                self._total_batches += 1
                for it, pred in zip(active, preds):
                    if not it.future.done():
                        it.future.set_result(pred)

    def stats(self) -> Dict[str, Any]:
        """Return runtime metrics for observability and /health reporting."""
        avg_batch = (
            round(self._total_requests / self._total_batches, 2)
            if self._total_batches > 0
            else 0.0
        )
        queue_depth = self._queue.qsize() if self._queue is not None else 0
        return {
            "enabled": True,
            "max_batch_size": self.max_batch_size,
            "max_wait_ms": self.max_wait_ms,
            "max_queue_size": self.max_queue_size,
            "current_queue_depth": queue_depth,
            "total_requests": self._total_requests,
            "total_batches": self._total_batches,
            "avg_batch_size": avg_batch,
            "rejected_count": self._rejected_count,
        }
