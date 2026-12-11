from __future__ import annotations

import json
import time
import uuid
from typing import Any

import redis
from redis.exceptions import ResponseError

from app.core.config import settings
from app.queue.query_controls import create_query_redis_client


_STREAM = "agentic-graphrag:query-jobs"
_GROUP = "query-workers"
_QUEUED_SET = "agentic-graphrag:query-jobs:queued"
_JOB_KEY_PREFIX = "agentic-graphrag:query-job:"
_ENQUEUE_SCRIPT = """
if redis.call('ZCARD', KEYS[2]) >= tonumber(ARGV[3]) then
    return 0
end
redis.call('HSET', KEYS[3],
    'status', 'queued',
    'payload', ARGV[2],
    'created_at', ARGV[4])
redis.call('ZADD', KEYS[2], ARGV[4], ARGV[1])
redis.call('XADD', KEYS[1], '*', 'job_id', ARGV[1])
return 1
"""


class QueryQueueFullError(Exception):
    pass


class QueryJobQueue:
    def __init__(
        self,
        redis_url: str | None = None,
        client: Any | None = None,
        max_size: int | None = None,
        retention_seconds: int | None = None,
        recovery_idle_seconds: int | None = None,
    ) -> None:
        self.client = client or (
            redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=5,
            )
            if redis_url
            else create_query_redis_client()
        )
        self.max_size = max_size or settings.query_queue_max_size
        self.retention_seconds = retention_seconds or settings.query_job_retention_seconds
        self.recovery_idle_ms = (
            (recovery_idle_seconds or settings.query_job_recovery_idle_seconds) * 1000
        )

    def submit(self, payload: dict[str, Any]) -> str:
        self._ensure_group()
        job_id = str(uuid.uuid4())
        now = str(time.time())
        enqueued = self.client.eval(
            _ENQUEUE_SCRIPT,
            3,
            _STREAM,
            _QUEUED_SET,
            self._job_key(job_id),
            job_id,
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
            self.max_size,
            now,
        )
        if not enqueued:
            raise QueryQueueFullError("The query queue is full.")
        return job_id

    def submit_cached_response(
        self,
        result: dict[str, Any],
        tenant_id: str,
    ) -> str:
        job_id = str(uuid.uuid4())
        now = str(time.time())
        self.client.hset(
            self._job_key(job_id),
            mapping={
                "status": "succeeded",
                "result": json.dumps(result, separators=(",", ":"), ensure_ascii=False),
                "tenant_id": tenant_id,
                "created_at": now,
                "completed_at": now,
            },
        )
        self.client.expire(self._job_key(job_id), self.retention_seconds)
        return job_id

    def get(
        self,
        job_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        if not self._valid_job_id(job_id):
            return None
        fields = self.client.hgetall(self._job_key(job_id))
        if not fields:
            return None
        if tenant_id is not None:
            job_tenant_id = fields.get("tenant_id")
            if job_tenant_id is None and fields.get("payload"):
                payload = json.loads(fields["payload"])
                if not isinstance(payload, dict):
                    raise ValueError(f"Query job {job_id} has an invalid request payload.")
                job_tenant_id = payload.get("tenant_id")
            if job_tenant_id != tenant_id:
                return None
        job: dict[str, Any] = {
            "job_id": job_id,
            "status": fields["status"],
            "created_at": fields.get("created_at"),
        }
        if "result" in fields:
            job["result"] = json.loads(fields["result"])
        if "error" in fields:
            job["error"] = fields["error"]
        return job

    def get_request(self, job_id: str) -> dict[str, Any] | None:
        if not self._valid_job_id(job_id):
            return None
        payload = self.client.hget(self._job_key(job_id), "payload")
        if payload is None:
            return None
        request = json.loads(payload)
        if not isinstance(request, dict):
            raise ValueError(f"Query job {job_id} has an invalid request payload.")
        return request

    def claim(self, consumer: str, block_ms: int = 1000) -> tuple[str, str] | None:
        self._ensure_group()
        reclaimed = self.client.xautoclaim(
            _STREAM,
            _GROUP,
            consumer,
            self.recovery_idle_ms,
            start_id="0-0",
            count=1,
        )
        messages = reclaimed[1] if reclaimed else []
        if not messages:
            response = self.client.xreadgroup(
                _GROUP,
                consumer,
                {_STREAM: ">"},
                count=1,
                block=block_ms,
            )
            messages = response[0][1] if response else []
        if not messages:
            return None

        message_id, values = messages[0]
        job_id = values["job_id"]
        self.client.hset(
            self._job_key(job_id),
            mapping={"status": "processing", "started_at": str(time.time())},
        )
        return message_id, job_id

    def complete(
        self,
        message_id: str,
        job_id: str,
        result: dict[str, Any],
    ) -> None:
        self.client.hset(
            self._job_key(job_id),
            mapping={
                "status": "succeeded",
                "result": json.dumps(result, separators=(",", ":"), ensure_ascii=False),
                "completed_at": str(time.time()),
            },
        )
        self.client.expire(self._job_key(job_id), self.retention_seconds)
        self._acknowledge(message_id, job_id)

    def fail(self, message_id: str, job_id: str) -> None:
        self.client.hset(
            self._job_key(job_id),
            mapping={
                "status": "failed",
                "error": "Query processing failed; see service logs.",
                "completed_at": str(time.time()),
            },
        )
        self.client.expire(self._job_key(job_id), self.retention_seconds)
        self._acknowledge(message_id, job_id)

    def _ensure_group(self) -> None:
        try:
            self.client.xgroup_create(_STREAM, _GROUP, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def _acknowledge(self, message_id: str, job_id: str) -> None:
        self.client.xack(_STREAM, _GROUP, message_id)
        self.client.xdel(_STREAM, message_id)
        self.client.zrem(_QUEUED_SET, job_id)

    @staticmethod
    def _job_key(job_id: str) -> str:
        return f"{_JOB_KEY_PREFIX}{job_id}"

    @staticmethod
    def _valid_job_id(job_id: str) -> bool:
        try:
            uuid.UUID(job_id)
        except ValueError:
            return False
        return True
