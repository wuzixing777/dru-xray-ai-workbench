import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, AsyncIterator, Dict, List, Optional

from .config import PipelineConfig

logger = logging.getLogger("dru.task_queue")


class TaskStatus(str, Enum):
    QUEUED = "QUEUED"
    DETECTING = "DETECTING"
    SEGMENTING = "SEGMENTING"
    CLASSIFYING = "CLASSIFYING"
    REPORTING = "REPORTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


TERMINAL_STATUSES = {TaskStatus.COMPLETED.value, TaskStatus.FAILED.value}

STAGE_PROGRESS: Dict[str, int] = {
    TaskStatus.QUEUED.value: 5,
    TaskStatus.DETECTING.value: 25,
    TaskStatus.SEGMENTING.value: 50,
    TaskStatus.CLASSIFYING.value: 75,
    TaskStatus.REPORTING.value: 90,
    TaskStatus.COMPLETED.value: 100,
    TaskStatus.FAILED.value: 100,
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TaskMessage:
    stream_id: str
    task_id: str
    case_id: str
    filename: str
    attempt: int = 1
    manual_bbox: Optional[List[int]] = None
    actor: Optional[str] = None
    is_reeval: bool = False


@dataclass
class TaskEvent:
    event_id: str
    task_id: str
    stage: str
    progress: int
    message: str
    timestamp: str
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TaskBroker(ABC):
    """Abstract async task broker supporting Redis Streams and in-memory fallback."""

    backend_name: str = "abstract"

    @abstractmethod
    async def start(self) -> None:
        """Initialize connections / consumer groups."""

    @abstractmethod
    async def close(self) -> None:
        """Cleanly close broker resources."""

    @abstractmethod
    async def enqueue(
        self,
        task_id: str,
        case_id: str,
        filename: str,
        original_image_url: Optional[str],
        manual_bbox: Optional[List[int]] = None,
        actor: Optional[str] = None,
        is_reeval: bool = False,
    ) -> Dict[str, Any]:
        """Persist initial task state and enqueue it for worker processing."""

    @abstractmethod
    async def consume(
        self, consumer_name: str, block_ms: int = 500
    ) -> Optional[TaskMessage]:
        """Claim or read one pending task message for a worker."""

    @abstractmethod
    async def ack(self, stream_id: str) -> None:
        """Acknowledge successful processing of a task message."""

    @abstractmethod
    async def retry_or_dlq(
        self, msg: TaskMessage, error: str, max_retries: int
    ) -> bool:
        """Requeue message if attempt < max_retries, else route to DLQ and mark FAILED."""

    @abstractmethod
    async def publish_event(
        self,
        task_id: str,
        stage: str,
        message: str,
        payload: Optional[Dict[str, Any]] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> TaskEvent:
        """Append a stage progress event and update task snapshot."""

    @abstractmethod
    async def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Fetch current task snapshot by task_id."""

    @abstractmethod
    async def list_tasks(self, limit: int = 30) -> List[Dict[str, Any]]:
        """List recent tasks ordered newest-first."""

    @abstractmethod
    def subscribe_events(
        self,
        task_id: str,
        last_event_id: Optional[str] = None,
        heartbeat_s: float = 15.0,
    ) -> AsyncIterator[Optional[TaskEvent]]:
        """Yield TaskEvents (with replay after last_event_id) or None for SSE heartbeats."""

    @abstractmethod
    async def stats(self) -> Dict[str, Any]:
        """Return queue runtime stats for /health."""


class InMemoryTaskBroker(TaskBroker):
    """Zero-dependency in-process async task broker with SSE replay & DLQ."""

    backend_name = "memory"

    def __init__(self, max_retained_tasks: int = 200) -> None:
        self._max_retained_tasks = max(1, int(max_retained_tasks))
        self._queue: Optional[asyncio.Queue[TaskMessage]] = None
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._task_order: List[str] = []
        self._events: Dict[str, List[TaskEvent]] = {}
        self._conds: Dict[str, asyncio.Condition] = {}
        self._dlq: List[Dict[str, Any]] = []
        self._seq = 0
        self._event_seq = 0

    async def start(self) -> None:
        if self._queue is None:
            self._queue = asyncio.Queue()

    async def close(self) -> None:
        for cond in self._conds.values():
            async with cond:
                cond.notify_all()
        self._queue = None

    def _get_cond(self, task_id: str) -> asyncio.Condition:
        if task_id not in self._conds:
            self._conds[task_id] = asyncio.Condition()
        return self._conds[task_id]

    async def enqueue(
        self,
        task_id: str,
        case_id: str,
        filename: str,
        original_image_url: Optional[str],
        manual_bbox: Optional[List[int]] = None,
        actor: Optional[str] = None,
        is_reeval: bool = False,
    ) -> Dict[str, Any]:
        if self._queue is None:
            await self.start()
        assert self._queue is not None

        now = _utc_now_iso()
        snapshot: Dict[str, Any] = {
            "task_id": task_id,
            "case_id": case_id,
            "filename": filename,
            "status": TaskStatus.QUEUED.value,
            "progress": STAGE_PROGRESS[TaskStatus.QUEUED.value],
            "message": "任务已进入异步推理队列",
            "attempt": 1,
            "original_image_url": original_image_url,
            "stages": {},
            "result": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        self._tasks[task_id] = snapshot
        self._task_order.insert(0, task_id)
        while len(self._task_order) > self._max_retained_tasks:
            evicted_id = self._task_order.pop()
            self._tasks.pop(evicted_id, None)
            self._events.pop(evicted_id, None)
            evicted_cond = self._conds.pop(evicted_id, None)
            if evicted_cond is not None:
                async with evicted_cond:
                    evicted_cond.notify_all()
        self._events[task_id] = []
        self._get_cond(task_id)

        await self.publish_event(
            task_id,
            TaskStatus.QUEUED.value,
            "任务已入列，等待 GPU Worker 消费",
            payload={"original_image_url": original_image_url},
        )
        self._seq += 1
        await self._queue.put(
            TaskMessage(
                stream_id=f"mem-{self._seq}",
                task_id=task_id,
                case_id=case_id,
                filename=filename,
                attempt=1,
                manual_bbox=list(manual_bbox) if manual_bbox is not None else None,
                actor=actor,
                is_reeval=is_reeval,
            )
        )
        return dict(self._tasks[task_id])

    async def consume(
        self, consumer_name: str, block_ms: int = 500
    ) -> Optional[TaskMessage]:
        if self._queue is None:
            return None
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=block_ms / 1000.0)
        except asyncio.TimeoutError:
            return None

    async def ack(self, stream_id: str) -> None:
        if self._queue is not None:
            self._queue.task_done()

    async def retry_or_dlq(
        self, msg: TaskMessage, error: str, max_retries: int
    ) -> bool:
        await self.ack(msg.stream_id)
        if msg.attempt < max_retries and self._queue is not None:
            next_attempt = msg.attempt + 1
            self._seq += 1
            snap = self._tasks.get(msg.task_id)
            if snap is not None:
                snap["attempt"] = next_attempt
                snap["updated_at"] = _utc_now_iso()
            await self.publish_event(
                msg.task_id,
                TaskStatus.QUEUED.value,
                f"任务执行异常，准备第 {next_attempt} 次重试: {error}",
                payload={"attempt": next_attempt, "retry_reason": error},
            )
            await self._queue.put(
                TaskMessage(
                    stream_id=f"mem-{self._seq}",
                    task_id=msg.task_id,
                    case_id=msg.case_id,
                    filename=msg.filename,
                    attempt=next_attempt,
                    manual_bbox=list(msg.manual_bbox) if msg.manual_bbox is not None else None,
                    actor=msg.actor,
                    is_reeval=msg.is_reeval,
                )
            )
            return True

        self._dlq.append(
            {
                "task_id": msg.task_id,
                "case_id": msg.case_id,
                "filename": msg.filename,
                "attempt": msg.attempt,
                "error": error,
                "failed_at": _utc_now_iso(),
            }
        )
        await self.publish_event(
            msg.task_id,
            TaskStatus.FAILED.value,
            f"任务失败并进入死信队列 (attempt={msg.attempt}): {error}",
            payload={"dlq": True, "attempt": msg.attempt},
            error=error,
        )
        return False

    async def publish_event(
        self,
        task_id: str,
        stage: str,
        message: str,
        payload: Optional[Dict[str, Any]] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> TaskEvent:
        self._event_seq += 1
        event_id = str(self._event_seq)
        progress = STAGE_PROGRESS.get(stage, 0)
        now = _utc_now_iso()
        ev_payload = dict(payload or {})
        ev = TaskEvent(
            event_id=event_id,
            task_id=task_id,
            stage=stage,
            progress=progress,
            message=message,
            timestamp=now,
            payload=ev_payload,
        )
        self._events.setdefault(task_id, []).append(ev)

        snap = self._tasks.get(task_id)
        if snap is not None:
            snap["status"] = stage
            snap["progress"] = progress
            snap["message"] = message
            snap["updated_at"] = now
            if ev_payload:
                snap["stages"][stage] = ev_payload
            if result is not None:
                snap["result"] = result
            if error is not None:
                snap["error"] = error

        cond = self._get_cond(task_id)
        async with cond:
            cond.notify_all()
        return ev

    async def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        snap = self._tasks.get(task_id)
        return dict(snap) if snap is not None else None

    async def list_tasks(self, limit: int = 30) -> List[Dict[str, Any]]:
        return [
            dict(self._tasks[tid])
            for tid in self._task_order[: max(1, limit)]
            if tid in self._tasks
        ]

    async def subscribe_events(
        self,
        task_id: str,
        last_event_id: Optional[str] = None,
        heartbeat_s: float = 15.0,
    ) -> AsyncIterator[Optional[TaskEvent]]:
        last_seen = 0
        if last_event_id:
            try:
                last_seen = int(last_event_id)
            except ValueError:
                last_seen = 0

        idx = 0
        cond = self._get_cond(task_id)
        while True:
            events = self._events.get(task_id, [])
            while idx < len(events):
                ev = events[idx]
                idx += 1
                if int(ev.event_id) <= last_seen:
                    continue
                last_seen = int(ev.event_id)
                yield ev
                if ev.stage in TERMINAL_STATUSES:
                    return

            snap = self._tasks.get(task_id)
            if snap is not None and snap["status"] in TERMINAL_STATUSES:
                return

            async with cond:
                if idx < len(self._events.get(task_id, [])):
                    continue
                try:
                    await asyncio.wait_for(cond.wait(), timeout=heartbeat_s)
                except asyncio.TimeoutError:
                    yield None

    async def stats(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_name,
            "stream_length": self._queue.qsize() if self._queue is not None else 0,
            "dlq_length": len(self._dlq),
            "tracked_tasks": len(self._tasks),
        }


class RedisStreamBroker(TaskBroker):
    """Production Redis Streams task broker with Consumer Group, XACK, XAUTOCLAIM, and DLQ."""

    backend_name = "redis"

    def __init__(
        self,
        redis_url: str,
        stream_key: str = "dru:tasks:stream",
        dlq_key: str = "dru:tasks:dlq",
        consumer_group: str = "dru-workers",
        task_ttl_s: int = 86400,
        claim_min_idle_ms: int = 60000,
        redis_client: Optional[Any] = None,
    ) -> None:
        self.redis_url = redis_url
        self.stream_key = stream_key
        self.dlq_key = dlq_key
        self.consumer_group = consumer_group
        self.task_ttl_s = int(task_ttl_s)
        self.claim_min_idle_ms = int(claim_min_idle_ms)
        self._redis = redis_client
        self._owns_client = redis_client is None
        self._last_claim_check = 0.0

    def _task_key(self, task_id: str) -> str:
        return f"dru:task:{task_id}"

    def _event_stream_key(self, task_id: str) -> str:
        return f"dru:task:{task_id}:events"

    def _recent_list_key(self) -> str:
        return "dru:tasks:recent"

    async def start(self) -> None:
        if self._redis is None:
            import redis.asyncio as aioredis

            self._redis = aioredis.from_url(self.redis_url, decode_responses=True)
        try:
            await self._redis.xgroup_create(
                self.stream_key, self.consumer_group, id="0", mkstream=True
            )
        except Exception as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def close(self) -> None:
        if self._redis is not None and self._owns_client:
            await self._redis.aclose()
            self._redis = None

    async def enqueue(
        self,
        task_id: str,
        case_id: str,
        filename: str,
        original_image_url: Optional[str],
        manual_bbox: Optional[List[int]] = None,
        actor: Optional[str] = None,
        is_reeval: bool = False,
    ) -> Dict[str, Any]:
        assert self._redis is not None
        now = _utc_now_iso()
        mapping = {
            "task_id": task_id,
            "case_id": case_id,
            "filename": filename,
            "status": TaskStatus.QUEUED.value,
            "progress": str(STAGE_PROGRESS[TaskStatus.QUEUED.value]),
            "message": "任务已进入 Redis Streams 队列",
            "attempt": "1",
            "original_image_url": original_image_url or "",
            "stages_json": "{}",
            "result_json": "",
            "error": "",
            "created_at": now,
            "updated_at": now,
        }
        tkey = self._task_key(task_id)
        await self._redis.hset(tkey, mapping=mapping)
        await self._redis.expire(tkey, self.task_ttl_s)
        await self._redis.lpush(self._recent_list_key(), task_id)
        await self._redis.ltrim(self._recent_list_key(), 0, 199)

        await self.publish_event(
            task_id,
            TaskStatus.QUEUED.value,
            "任务已入列，等待 GPU Worker 消费",
            payload={"original_image_url": original_image_url},
        )
        await self._redis.xadd(
            self.stream_key,
            {
                "task_id": task_id,
                "case_id": case_id,
                "filename": filename,
                "attempt": "1",
                "manual_bbox_json": json.dumps(manual_bbox) if manual_bbox is not None else "",
                "actor": actor or "",
                "is_reeval": "1" if is_reeval else "0",
            },
        )
        snap = await self.get_task(task_id)
        assert snap is not None
        return snap

    async def consume(
        self, consumer_name: str, block_ms: int = 500
    ) -> Optional[TaskMessage]:
        assert self._redis is not None
        now = time.monotonic()
        if now - self._last_claim_check >= 5.0:
            self._last_claim_check = now
            try:
                claimed = await self._redis.xautoclaim(
                    self.stream_key,
                    self.consumer_group,
                    consumer_name,
                    min_idle_time=self.claim_min_idle_ms,
                    start_id="0-0",
                    count=1,
                )
                entries = claimed[1] if isinstance(claimed, (list, tuple)) and len(claimed) > 1 else []
                if entries:
                    stream_id, fields = entries[0]
                    raw_bbox = fields.get("manual_bbox_json") or ""
                    return TaskMessage(
                        stream_id=str(stream_id),
                        task_id=str(fields["task_id"]),
                        case_id=str(fields["case_id"]),
                        filename=str(fields.get("filename", "upload")),
                        attempt=int(fields.get("attempt", 1)),
                        manual_bbox=json.loads(raw_bbox) if raw_bbox else None,
                        actor=str(fields.get("actor") or "") or None,
                        is_reeval=str(fields.get("is_reeval", "0")) == "1",
                    )
            except Exception as exc:
                logger.debug("XAUTOCLAIM skipped: %s", exc)

        resp = await self._redis.xreadgroup(
            groupname=self.consumer_group,
            consumername=consumer_name,
            streams={self.stream_key: ">"},
            count=1,
            block=block_ms,
        )
        if not resp:
            return None
        _, entries = resp[0]
        if not entries:
            return None
        stream_id, fields = entries[0]
        raw_bbox = fields.get("manual_bbox_json") or ""
        return TaskMessage(
            stream_id=str(stream_id),
            task_id=str(fields["task_id"]),
            case_id=str(fields["case_id"]),
            filename=str(fields.get("filename", "upload")),
            attempt=int(fields.get("attempt", 1)),
            manual_bbox=json.loads(raw_bbox) if raw_bbox else None,
            actor=str(fields.get("actor") or "") or None,
            is_reeval=str(fields.get("is_reeval", "0")) == "1",
        )

    async def ack(self, stream_id: str) -> None:
        assert self._redis is not None
        await self._redis.xack(self.stream_key, self.consumer_group, stream_id)

    async def retry_or_dlq(
        self, msg: TaskMessage, error: str, max_retries: int
    ) -> bool:
        assert self._redis is not None
        if msg.attempt < max_retries:
            next_attempt = msg.attempt + 1
            await self._redis.hset(
                self._task_key(msg.task_id),
                mapping={"attempt": str(next_attempt), "updated_at": _utc_now_iso()},
            )
            await self.publish_event(
                msg.task_id,
                TaskStatus.QUEUED.value,
                f"任务执行异常，准备第 {next_attempt} 次重试: {error}",
                payload={"attempt": next_attempt, "retry_reason": error},
            )
            await self._redis.xadd(
                self.stream_key,
                {
                    "task_id": msg.task_id,
                    "case_id": msg.case_id,
                    "filename": msg.filename,
                    "attempt": str(next_attempt),
                    "manual_bbox_json": json.dumps(msg.manual_bbox) if msg.manual_bbox is not None else "",
                    "actor": msg.actor or "",
                    "is_reeval": "1" if msg.is_reeval else "0",
                },
            )
            await self.ack(msg.stream_id)
            return True

        await self._redis.xadd(
            self.dlq_key,
            {
                "task_id": msg.task_id,
                "case_id": msg.case_id,
                "filename": msg.filename,
                "attempt": str(msg.attempt),
                "error": error,
                "failed_at": _utc_now_iso(),
            },
        )
        await self.publish_event(
            msg.task_id,
            TaskStatus.FAILED.value,
            f"任务失败并进入死信队列 (attempt={msg.attempt}): {error}",
            payload={"dlq": True, "attempt": msg.attempt},
            error=error,
        )
        await self.ack(msg.stream_id)
        return False

    async def publish_event(
        self,
        task_id: str,
        stage: str,
        message: str,
        payload: Optional[Dict[str, Any]] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> TaskEvent:
        assert self._redis is not None
        now = _utc_now_iso()
        progress = STAGE_PROGRESS.get(stage, 0)
        ev_payload = dict(payload or {})
        ev_stream = self._event_stream_key(task_id)
        event_id = await self._redis.xadd(
            ev_stream,
            {
                "task_id": task_id,
                "stage": stage,
                "progress": str(progress),
                "message": message,
                "timestamp": now,
                "payload_json": json.dumps(ev_payload, ensure_ascii=False),
            },
        )
        await self._redis.expire(ev_stream, self.task_ttl_s)

        tkey = self._task_key(task_id)
        raw_stages = await self._redis.hget(tkey, "stages_json")
        stages = json.loads(raw_stages) if raw_stages else {}
        if ev_payload:
            stages[stage] = ev_payload

        updates: Dict[str, str] = {
            "status": stage,
            "progress": str(progress),
            "message": message,
            "stages_json": json.dumps(stages, ensure_ascii=False),
            "updated_at": now,
        }
        if result is not None:
            updates["result_json"] = json.dumps(result, ensure_ascii=False)
        if error is not None:
            updates["error"] = error
        await self._redis.hset(tkey, mapping=updates)
        await self._redis.expire(tkey, self.task_ttl_s)

        return TaskEvent(
            event_id=str(event_id),
            task_id=task_id,
            stage=stage,
            progress=progress,
            message=message,
            timestamp=now,
            payload=ev_payload,
        )

    def _hash_to_dict(self, data: Dict[str, str]) -> Optional[Dict[str, Any]]:
        if not data:
            return None
        return {
            "task_id": data["task_id"],
            "case_id": data["case_id"],
            "filename": data["filename"],
            "status": data["status"],
            "progress": int(data.get("progress", 0)),
            "message": data.get("message", ""),
            "attempt": int(data.get("attempt", 1)),
            "original_image_url": data.get("original_image_url") or None,
            "stages": json.loads(data["stages_json"]) if data.get("stages_json") else {},
            "result": json.loads(data["result_json"]) if data.get("result_json") else None,
            "error": data.get("error") or None,
            "created_at": data.get("created_at", ""),
            "updated_at": data.get("updated_at", ""),
        }

    async def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        assert self._redis is not None
        data = await self._redis.hgetall(self._task_key(task_id))
        return self._hash_to_dict(data)

    async def list_tasks(self, limit: int = 30) -> List[Dict[str, Any]]:
        assert self._redis is not None
        ids = await self._redis.lrange(self._recent_list_key(), 0, max(0, limit - 1))
        items: List[Dict[str, Any]] = []
        for tid in ids:
            snap = await self.get_task(tid)
            if snap is not None:
                items.append(snap)
        return items

    async def subscribe_events(
        self,
        task_id: str,
        last_event_id: Optional[str] = None,
        heartbeat_s: float = 15.0,
    ) -> AsyncIterator[Optional[TaskEvent]]:
        assert self._redis is not None
        cursor = last_event_id or "0-0"
        ev_stream = self._event_stream_key(task_id)
        last_activity = time.monotonic()

        while True:
            resp = await self._redis.xread({ev_stream: cursor}, count=50, block=1000)
            if resp:
                _, entries = resp[0]
                for entry_id, fields in entries:
                    cursor = str(entry_id)
                    last_activity = time.monotonic()
                    ev = TaskEvent(
                        event_id=cursor,
                        task_id=str(fields.get("task_id", task_id)),
                        stage=str(fields["stage"]),
                        progress=int(fields.get("progress", 0)),
                        message=str(fields.get("message", "")),
                        timestamp=str(fields.get("timestamp", "")),
                        payload=json.loads(fields["payload_json"])
                        if fields.get("payload_json")
                        else {},
                    )
                    yield ev
                    if ev.stage in TERMINAL_STATUSES:
                        return
            else:
                snap = await self.get_task(task_id)
                if snap is not None and snap["status"] in TERMINAL_STATUSES:
                    return
                if time.monotonic() - last_activity >= heartbeat_s:
                    last_activity = time.monotonic()
                    yield None

    async def stats(self) -> Dict[str, Any]:
        assert self._redis is not None
        stream_len = await self._redis.xlen(self.stream_key)
        dlq_len = await self._redis.xlen(self.dlq_key)
        return {
            "backend": self.backend_name,
            "stream_key": self.stream_key,
            "consumer_group": self.consumer_group,
            "stream_length": int(stream_len),
            "dlq_length": int(dlq_len),
        }


def create_task_broker(cfg: PipelineConfig) -> TaskBroker:
    """Factory selecting RedisStreamBroker or InMemoryTaskBroker based on config."""
    mode = cfg.queue_backend.strip().lower()
    if mode == "redis" or (mode == "auto" and cfg.redis_url.strip()):
        if not cfg.redis_url.strip():
            raise ValueError("DRU_QUEUE_BACKEND=redis requires REDIS_URL to be set")
        return RedisStreamBroker(
            redis_url=cfg.redis_url.strip(),
            stream_key=cfg.redis_stream_key,
            dlq_key=cfg.redis_dlq_key,
            consumer_group=cfg.redis_consumer_group,
            task_ttl_s=cfg.task_ttl_s,
        )
    return InMemoryTaskBroker()
