from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ResponseError

from app.api.routes import query as query_route
from app.core.auth import AuthenticatedPrincipal, authenticate_request
from app.main import app
from app.queue.query_jobs import QueryJobQueue, QueryQueueFullError
from app.workers.query_worker import QueryWorker


_PRINCIPAL = AuthenticatedPrincipal(
    subject="auth0|user-1",
    tenant_id="org_test",
    permissions=frozenset({"query:run", "query:read"}),
)


class _FakeRedis:
    def __init__(self) -> None:
        self.queued: set[str] = set()
        self.jobs: dict[str, dict[str, str]] = {}
        self.stream: list[tuple[str, dict[str, str]]] = []
        self.pending: dict[str, tuple[str, dict[str, str]]] = {}
        self.expiry: dict[str, int] = {}
        self.sequence = 0
        self.group_created = False

    def xgroup_create(self, *_args: Any, **_kwargs: Any) -> None:
        if self.group_created:
            raise ResponseError("BUSYGROUP Consumer Group name already exists")
        self.group_created = True

    def eval(self, _script: str, _numkeys: int, *_args: Any) -> int:
        if "redis.call('TIME')" in _script:
            return (1, 0)
        job_id, payload, max_size, created_at = _args[3:]
        if len(self.queued) >= int(max_size):
            return 0
        key = f"agentic-graphrag:query-job:{job_id}"
        self.jobs[key] = {
            "status": "queued",
            "payload": payload,
            "created_at": created_at,
        }
        self.queued.add(job_id)
        self.sequence += 1
        self.stream.append((f"{self.sequence}-0", {"job_id": job_id}))
        return 1

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.jobs.get(key, {}))

    def hget(self, key: str, field: str) -> str | None:
        return self.jobs.get(key, {}).get(field)

    def get(self, key: str) -> str | None:
        return getattr(self, "values", {}).get(key)

    def setex(self, key: str, _ttl: int, value: str) -> None:
        if not hasattr(self, "values"):
            self.values: dict[str, str] = {}
        self.values[key] = value

    def xautoclaim(self, *_args: Any, **_kwargs: Any) -> tuple[str, list[Any], list[Any]]:
        return "0-0", [], []

    def xreadgroup(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        if not self.stream:
            return []
        entry = self.stream.pop(0)
        self.pending[entry[0]] = entry
        return [("agentic-graphrag:query-jobs", [entry])]

    def zrem(self, _key: str, job_id: str) -> int:
        before = len(self.queued)
        self.queued.discard(job_id)
        return before - len(self.queued)

    def hset(self, key: str, mapping: dict[str, str]) -> None:
        self.jobs.setdefault(key, {}).update(mapping)

    def expire(self, key: str, seconds: int) -> bool:
        self.expiry[key] = seconds
        return True

    def xack(self, _stream: str, _group: str, message_id: str) -> int:
        self.pending.pop(message_id, None)
        return 1

    def xdel(self, _stream: str, _message_id: str) -> int:
        return 1


def _request() -> dict[str, Any]:
    return {
        "query": "question",
        "top_k": 5,
        "include_graph": True,
        "tenant_id": "default",
    }


def test_query_queue_bounds_admission_and_round_trips_job_status() -> None:
    client = _FakeRedis()
    queue = QueryJobQueue(client=client, max_size=1, retention_seconds=120)

    job_id = queue.submit(_request())
    with pytest.raises(QueryQueueFullError):
        queue.submit(_request())

    assert queue.get(job_id) == {
        "job_id": job_id,
        "status": "queued",
        "created_at": client.jobs[f"agentic-graphrag:query-job:{job_id}"]["created_at"],
    }
    assert queue.get_request(job_id) == _request()


def test_query_job_status_is_hidden_from_other_tenants() -> None:
    client = _FakeRedis()
    queue = QueryJobQueue(client=client)
    request = {**_request(), "tenant_id": "org_tenant-a"}
    job_id = queue.submit(request)

    assert queue.get(job_id, tenant_id="org_tenant-a") is not None
    assert queue.get(job_id, tenant_id="org_tenant-b") is None


def test_cached_query_job_status_is_scoped_to_its_tenant() -> None:
    client = _FakeRedis()
    queue = QueryJobQueue(client=client)
    job_id = queue.submit_cached_response(
        {"answer": "tenant answer"},
        tenant_id="org_tenant-a",
    )

    assert queue.get(job_id, tenant_id="org_tenant-a") is not None
    assert queue.get(job_id, tenant_id="org_tenant-b") is None


def test_query_queue_capacity_includes_active_jobs_until_completion() -> None:
    client = _FakeRedis()
    queue = QueryJobQueue(client=client, max_size=1)
    job_id = queue.submit(_request())
    claimed = queue.claim("worker-a", block_ms=1)
    assert claimed is not None

    with pytest.raises(QueryQueueFullError):
        queue.submit(_request())

    queue.complete(claimed[0], job_id, {"answer": "done"})
    assert queue.submit(_request())


def test_query_worker_runs_job_and_stores_standard_query_response() -> None:
    client = _FakeRedis()
    queue = QueryJobQueue(client=client)
    job_id = queue.submit(_request())
    calls: list[tuple[str, dict[str, Any]]] = []

    def runner(query: str, **kwargs: Any) -> dict[str, Any]:
        calls.append((query, kwargs))
        return {
            "results": [{"document_id": "doc-1"}],
            "contexts": [{"document_id": "doc-1", "text": "context"}],
            "answer": "answer",
            "citations": [{"citation_id": "[1]"}],
            "needs_review": False,
        }

    worker = QueryWorker(queue=queue, runner=runner, concurrency=2)
    assert worker.run_once(consumer="worker-a", block_ms=1) is True

    job = queue.get(job_id)
    assert calls == [
        (
            "question",
            {
                "top_k": 5,
                "include_graph": True,
                "tenant_id": "default",
            },
        )
    ]
    assert job is not None
    assert job["status"] == "succeeded"
    assert job["result"]["answer"] == "answer"
    assert client.expiry[f"agentic-graphrag:query-job:{job_id}"] == 86400


def test_query_worker_marks_processing_failures_without_leaking_details() -> None:
    client = _FakeRedis()
    queue = QueryJobQueue(client=client)
    job_id = queue.submit(_request())

    def fail_runner(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("private provider details")

    worker = QueryWorker(queue=queue, runner=fail_runner)
    assert worker.run_once(consumer="worker-a", block_ms=1) is True

    job = queue.get(job_id)
    assert job is not None
    assert job["status"] == "failed"
    assert job["error"] == "Query processing failed; see service logs."
    assert "private provider details" not in json.dumps(job)


def test_query_job_route_returns_202_shape_and_reports_full_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(query_route, "_admit_query", lambda: None)
    monkeypatch.setattr(query_route, "_cached_query_response", lambda *_args: None)

    class _Queue:
        def submit(self, _payload: dict[str, Any]) -> str:
            return "queue-job-id"

    monkeypatch.setattr(query_route, "_query_job_queue", lambda: _Queue())
    response = query_route.submit_query_job(
        query_route.QueryRequest(query="question"),
        principal=_PRINCIPAL,
    )
    assert response == {
        "job_id": "queue-job-id",
        "status": "queued",
        "status_url": "/query/jobs/queue-job-id",
    }

    class _FullQueue:
        def submit(self, _payload: dict[str, Any]) -> str:
            raise QueryQueueFullError

    monkeypatch.setattr(query_route, "_query_job_queue", lambda: _FullQueue())
    with pytest.raises(query_route.HTTPException) as error:
        query_route.submit_query_job(
            query_route.QueryRequest(query="question"),
            principal=_PRINCIPAL,
        )
    assert error.value.status_code == 429


def test_query_job_http_contract_and_query_size_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(query_route, "_admit_query", lambda: None)
    monkeypatch.setattr(query_route, "_cached_query_response", lambda *_args: None)

    class _Queue:
        def submit(self, payload: dict[str, Any]) -> str:
            assert payload["query"] == "question"
            return "queue-job-id"

    monkeypatch.setattr(query_route, "_query_job_queue", lambda: _Queue())
    app.dependency_overrides[authenticate_request] = lambda: _PRINCIPAL
    client = TestClient(app)

    response = client.post("/query/jobs", json={"query": "question"})
    assert response.status_code == 202
    assert response.json() == {
        "job_id": "queue-job-id",
        "status": "queued",
        "status_url": "/query/jobs/queue-job-id",
    }

    oversized = client.post("/query/jobs", json={"query": "x" * 10001})
    assert oversized.status_code == 422


def test_query_job_status_route_returns_404_for_missing_or_invalid_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Queue:
        def get(self, _job_id: str, tenant_id: str | None = None) -> None:
            assert tenant_id == "org_test"
            return None

    monkeypatch.setattr(query_route, "_query_job_queue", lambda: _Queue())
    with pytest.raises(query_route.HTTPException) as error:
        query_route.get_query_job(str(uuid.uuid4()), principal=_PRINCIPAL)
    assert error.value.status_code == 404


def test_query_permissions_are_required_at_http_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    member = AuthenticatedPrincipal(
        subject="auth0|member",
        tenant_id="org_test",
        permissions=frozenset({"query:read"}),
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        authenticate_request,
        lambda: member,
    )
    response = TestClient(app).post("/query/jobs", json={"query": "question"})

    assert response.status_code == 403
