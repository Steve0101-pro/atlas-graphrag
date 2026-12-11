from __future__ import annotations

import hashlib
import json
import time
import unicodedata
import uuid
from typing import Any

import redis

from app.core.config import settings


_RATE_LIMIT_SCRIPT = """
local now = redis.call('TIME')
local now_ms = now[1] * 1000 + math.floor(now[2] / 1000)
local window_ms = tonumber(ARGV[1])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now_ms - window_ms)
local count = redis.call('ZCARD', KEYS[1])
local limit = tonumber(ARGV[2])
if count >= limit then
    local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
    local retry_ms = window_ms
    if oldest[2] then
        retry_ms = math.max(1, tonumber(oldest[2]) + window_ms - now_ms)
    end
    return {0, math.ceil(retry_ms / 1000)}
end
redis.call('ZADD', KEYS[1], now_ms, ARGV[3])
redis.call('PEXPIRE', KEYS[1], window_ms + 1000)
return {1, 0}
"""


class QueryRequestRateLimiter:
    def __init__(
        self,
        client: Any,
        requests_per_minute: int | None = None,
        window_seconds: int = 60,
    ) -> None:
        self.client = client
        self.requests_per_minute = (
            settings.query_requests_per_minute
            if requests_per_minute is None
            else requests_per_minute
        )
        self.window_ms = window_seconds * 1000

    def acquire(self) -> tuple[bool, int]:
        result = self.client.eval(
            _RATE_LIMIT_SCRIPT,
            1,
            "agentic-graphrag:query-rate-limit:global",
            self.window_ms,
            self.requests_per_minute,
            f"{time.time_ns()}-{uuid.uuid4()}",
        )
        return bool(int(result[0])), int(result[1])

    def wait_for_slot(self) -> None:
        while True:
            allowed, retry_after = self.acquire()
            if allowed:
                return
            time.sleep(max(retry_after, 1))


class QueryResponseCache:
    def __init__(
        self,
        client: Any,
        ttl_seconds: int | None = None,
    ) -> None:
        self.client = client
        self.ttl_seconds = (
            settings.query_cache_ttl_seconds
            if ttl_seconds is None
            else ttl_seconds
        )

    @staticmethod
    def key(
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        include_graph: bool,
    ) -> str:
        normalized_query = " ".join(
            unicodedata.normalize("NFKC", query).casefold().split()
        )
        cache_identity = json.dumps(
            {
                "tenant_id": tenant_id,
                "query": normalized_query,
                "top_k": top_k,
                "include_graph": include_graph,
                "response_version": 2,
                "primary_model": settings.nvidia_primary_model,
                "fallback_model": settings.nvidia_fallback_model,
                "reranker_model": settings.nvidia_rerank_model,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(cache_identity.encode("utf-8")).hexdigest()
        return f"agentic-graphrag:query-cache:{digest}"

    def get(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        include_graph: bool,
    ) -> dict[str, Any] | None:
        cached = self.client.get(
            self.key(
                query,
                tenant_id=tenant_id,
                top_k=top_k,
                include_graph=include_graph,
            )
        )
        if cached is None:
            return None
        response = json.loads(cached)
        if not isinstance(response, dict):
            raise ValueError("Cached query response must be a JSON object.")
        return response

    def set(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        include_graph: bool,
        response: dict[str, Any],
    ) -> None:
        self.client.setex(
            self.key(
                query,
                tenant_id=tenant_id,
                top_k=top_k,
                include_graph=include_graph,
            ),
            self.ttl_seconds,
            json.dumps(response, separators=(",", ":"), ensure_ascii=False),
        )


def create_query_redis_client() -> redis.Redis:
    if not settings.query_queue_redis_url:
        raise RuntimeError("QUERY_QUEUE_REDIS_URL is required for query controls.")
    return redis.Redis.from_url(
        settings.query_queue_redis_url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=5,
    )
