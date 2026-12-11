from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi import HTTPException

from app.api.routes import query as query_route
from app.queue.query_controls import QueryRequestRateLimiter, QueryResponseCache


class _RateLimitRedis:
    def __init__(self, result: tuple[int, int]) -> None:
        self.result = result
        self.call: tuple[Any, ...] | None = None

    def eval(self, *args: Any) -> tuple[int, int]:
        self.call = args
        return self.result


class _CacheRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.expiry: dict[str, int] = {}

    def get(self, key: str) -> str | None:
        return self.values.get(key)

    def setex(self, key: str, ttl_seconds: int, value: str) -> None:
        self.values[key] = value
        self.expiry[key] = ttl_seconds


def test_query_rate_limit_returns_global_redis_decision() -> None:
    client = _RateLimitRedis((0, 17))

    allowed, retry_after = QueryRequestRateLimiter(
        client,
        requests_per_minute=120,
    ).acquire()

    assert (allowed, retry_after) == (False, 17)
    assert client.call is not None
    assert client.call[1] == 1
    assert client.call[2] == "agentic-graphrag:query-rate-limit:global"
    assert client.call[3:5] == (60000, 120)


def test_query_admission_returns_retry_after_when_global_limit_is_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _RedisClient:
        def eval(self, *_args: Any) -> tuple[int, int]:
            return (0, 17)

    monkeypatch.setattr(query_route, "_query_redis_client", lambda: _RedisClient())

    with pytest.raises(HTTPException) as error:
        query_route._admit_query()

    assert error.value.status_code == 429
    assert error.value.headers == {"Retry-After": "17"}


def test_query_cache_is_tenant_and_retrieval_scope_isolated() -> None:
    client = _CacheRedis()
    cache = QueryResponseCache(client, ttl_seconds=90)
    response = {"answer": "grounded answer", "results": []}

    cache.set(
        "  How   to secure an account?  ",
        tenant_id="tenant-a",
        top_k=5,
        include_graph=True,
        response=response,
    )

    assert cache.get(
        "how to secure an account?",
        tenant_id="tenant-a",
        top_k=5,
        include_graph=True,
    ) == response
    assert cache.get(
        "how to secure an account?",
        tenant_id="tenant-b",
        top_k=5,
        include_graph=True,
    ) is None
    assert cache.get(
        "how to secure an account?",
        tenant_id="tenant-a",
        top_k=10,
        include_graph=True,
    ) is None
    assert next(iter(client.expiry.values())) == 90
    assert json.loads(next(iter(client.values.values()))) == response
