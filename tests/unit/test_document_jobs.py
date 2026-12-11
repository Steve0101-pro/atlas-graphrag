from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.auth import AuthenticatedPrincipal, authenticate_request
from app.core.config import settings
from app.api.routes import documents as documents_route


_PRINCIPAL = AuthenticatedPrincipal(
    subject="auth0|user-1",
    tenant_id="org_test",
    permissions=frozenset(
        {"documents:read", "documents:upload", "documents:retry"}
    ),
)


class _FakePostgres:
    def __init__(self) -> None:
        self.job: dict[str, Any] = {
            "job_id": "job-1",
            "status": "pending",
            "attempt_count": 0,
            "max_attempts": 5,
            "available_at": datetime.now(timezone.utc),
            "last_error": None,
            "document_id": None,
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        }
        self.enqueue_args: tuple[str, bytes, dict[str, Any]] | None = None

    def enqueue_ingestion_job(
        self,
        source_filename: str,
        source_bytes: bytes,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        self.enqueue_args = (source_filename, source_bytes, metadata)
        return self.job

    def get_ingestion_job(
        self,
        job_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        assert tenant_id == "org_test"
        return self.job if job_id == self.job["job_id"] else None

    def retry_ingestion_job(
        self,
        job_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        assert tenant_id == "org_test"
        if job_id != self.job["job_id"] or self.job["status"] != "failed":
            return None
        self.job["status"] = "pending"
        self.job["attempt_count"] = 0
        return self.job


def test_upload_queues_job_and_exposes_status_and_retry_endpoints(
    monkeypatch: Any,
) -> None:
    repository = _FakePostgres()
    monkeypatch.setattr(documents_route, "_repository", lambda: repository)
    app = FastAPI()
    app.include_router(documents_route.router)
    app.dependency_overrides[authenticate_request] = lambda: _PRINCIPAL
    client = TestClient(app)

    response = client.post(
        "/documents/upload",
        files={"file": ("C:\\fakepath\\policy", b"raw document", "text/plain")},
    )

    assert response.status_code == 202
    assert response.json() == {
        "job_id": "job-1",
        "status": "pending",
        "status_url": "/documents/jobs/job-1",
    }
    assert repository.enqueue_args == (
        "policy.txt",
        b"raw document",
        {"original_filename": "policy.txt", "tenant_id": "org_test"},
    )

    status_response = client.get("/documents/jobs/job-1")
    assert status_response.status_code == 200
    assert status_response.json()["status"] == "pending"
    assert "last_error" not in status_response.json()

    repository.job["status"] = "failed"
    retry_response = client.post("/documents/jobs/job-1/retry")
    assert retry_response.status_code == 202
    assert retry_response.json()["status"] == "pending"


def test_upload_rejects_file_over_configured_limit_without_queueing(
    monkeypatch: Any,
) -> None:
    repository = _FakePostgres()
    monkeypatch.setattr(documents_route, "_repository", lambda: repository)
    monkeypatch.setattr(settings, "max_upload_size_mib", 1)
    app = FastAPI()
    app.include_router(documents_route.router)
    app.dependency_overrides[authenticate_request] = lambda: _PRINCIPAL
    client = TestClient(app)

    response = client.post(
        "/documents/upload",
        files={"file": ("large.txt", b"x" * (1024 * 1024 + 1), "text/plain")},
    )

    assert response.status_code == 413
    assert "1 MiB" in response.json()["detail"]
    assert repository.enqueue_args is None


def test_upload_accepts_file_at_configured_limit(
    monkeypatch: Any,
) -> None:
    repository = _FakePostgres()
    monkeypatch.setattr(documents_route, "_repository", lambda: repository)
    monkeypatch.setattr(settings, "max_upload_size_mib", 1)
    app = FastAPI()
    app.include_router(documents_route.router)
    app.dependency_overrides[authenticate_request] = lambda: _PRINCIPAL
    client = TestClient(app)
    source_bytes = b"x" * (1024 * 1024)

    response = client.post(
        "/documents/upload",
        files={"file": ("large.txt", source_bytes, "text/plain")},
    )

    assert response.status_code == 202
    assert repository.enqueue_args is not None
    assert repository.enqueue_args[1] == source_bytes


def test_upload_rejects_empty_file_without_queueing(monkeypatch: Any) -> None:
    repository = _FakePostgres()
    monkeypatch.setattr(documents_route, "_repository", lambda: repository)
    app = FastAPI()
    app.include_router(documents_route.router)
    app.dependency_overrides[authenticate_request] = lambda: _PRINCIPAL
    client = TestClient(app)

    response = client.post(
        "/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file is empty."
    assert repository.enqueue_args is None


def test_document_member_cannot_upload_or_retry_without_admin_permissions(
    monkeypatch: Any,
) -> None:
    repository = _FakePostgres()
    monkeypatch.setattr(documents_route, "_repository", lambda: repository)
    app = FastAPI()
    app.include_router(documents_route.router)
    member = AuthenticatedPrincipal(
        subject="auth0|member",
        tenant_id="org_test",
        permissions=frozenset({"documents:read"}),
    )
    app.dependency_overrides[authenticate_request] = lambda: member
    client = TestClient(app)

    upload_response = client.post(
        "/documents/upload",
        files={"file": ("policy.txt", b"raw document", "text/plain")},
    )
    retry_response = client.post("/documents/jobs/job-1/retry")

    assert upload_response.status_code == 403
    assert retry_response.status_code == 403
    assert repository.enqueue_args is None
