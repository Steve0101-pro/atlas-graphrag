from __future__ import annotations

from pathlib import Path
from typing import Any

from app.workers.ingestion_worker import IngestionWorker


class _FakeRepository:
    def __init__(self) -> None:
        self.job = {
            "job_id": "job-1",
            "job_type": "ingest",
            "document_id": None,
            "source_filename": "C:\\fakepath\\policy.pdf",
            "source_bytes": b"document bytes",
            "metadata": {"original_filename": "policy.pdf"},
            "attempt_count": 1,
            "max_attempts": 5,
            "worker_id": "worker-1",
        }
        self.completed: tuple[str, str, str] | None = None
        self.failed: tuple[str, str, str, int] | None = None
        self.recovered_lease_seconds: int | None = None
        self.deleted: tuple[str, str] | None = None
        self.events: list[str] = []

    def recover_expired_ingestion_jobs(self, lease_seconds: int) -> None:
        self.recovered_lease_seconds = lease_seconds

    def claim_next_ingestion_job(self, worker_id: str) -> dict[str, Any]:
        self.job["worker_id"] = worker_id
        return self.job

    def complete_ingestion_job(self, job_id: str, worker_id: str, document_id: str) -> None:
        self.completed = (job_id, worker_id, document_id)

    def fail_ingestion_job(
        self,
        job_id: str,
        worker_id: str,
        error: str,
        retry_delay_seconds: int,
    ) -> None:
        self.failed = (job_id, worker_id, error, retry_delay_seconds)

    def heartbeat_ingestion_job(self, job_id: str, worker_id: str) -> None:
        return None

    def delete_document(self, document_id: str, tenant_id: str) -> None:
        self.deleted = (document_id, tenant_id)
        self.events.append(f"postgres:{document_id}:{tenant_id}")


class _FakeDeleteIndex:
    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self.events = events

    def delete_document_vectors(self, document_id: str) -> None:
        self.events.append(f"{self.name}:{document_id}")


class _FakeDeleteGraph:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def delete_document_graph(self, document_id: str) -> None:
        self.events.append(f"graph:{document_id}")

class _FakePipeline:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.source_bytes: bytes | None = None
        self.metadata: dict[str, Any] | None = None
        self.reindex_args: dict[str, Any] | None = None

    def run(self, source_path: str | Path, metadata: dict[str, Any]) -> dict[str, str]:
        if self.fail:
            raise RuntimeError("temporary indexing failure")
        self.source_bytes = Path(source_path).read_bytes()
        self.metadata = metadata
        return {"document_id": "doc-1"}

    def run_reindex(
        self,
        source_path: str | Path,
        metadata: dict[str, Any],
        logical_document_id: str,
        target_version_id: str,
        version_number: int,
    ) -> dict[str, str]:
        if self.fail:
            raise RuntimeError("temporary indexing failure")
        self.source_bytes = Path(source_path).read_bytes()
        self.metadata = metadata
        self.reindex_args = {
            "logical_document_id": logical_document_id,
            "target_version_id": target_version_id,
            "version_number": version_number,
        }
        return {"document_id": target_version_id}


def test_worker_claims_and_completes_persisted_job() -> None:
    repository = _FakeRepository()
    pipeline = _FakePipeline()
    worker = IngestionWorker(
        repository=repository,  # type: ignore[arg-type]
        pipeline=pipeline,  # type: ignore[arg-type]
        worker_id="worker-1",
    )

    assert worker.run_once() is True
    assert repository.recovered_lease_seconds == 300
    assert repository.completed == ("job-1", "worker-1", "doc-1")
    assert pipeline.source_bytes == b"document bytes"
    assert pipeline.metadata == {"original_filename": "policy.pdf"}


def test_worker_records_retry_for_failed_job() -> None:
    repository = _FakeRepository()
    worker = IngestionWorker(
        repository=repository,  # type: ignore[arg-type]
        pipeline=_FakePipeline(fail=True),  # type: ignore[arg-type]
        worker_id="worker-1",
    )

    assert worker.run_once() is True
    assert repository.failed == (
        "job-1",
        "worker-1",
        "RuntimeError: temporary indexing failure",
        2,
    )


def test_worker_deletes_external_copies_before_postgres_record() -> None:
    events: list[str] = []
    repository = _FakeRepository()
    repository.job.update(
        {
            "job_type": "delete",
            "document_id": "doc-1",
            "metadata": {"tenant_id": "tenant-a"},
        }
    )
    repository.events = events
    worker = IngestionWorker(
        repository=repository,  # type: ignore[arg-type]
        pipeline=_FakePipeline(),  # type: ignore[arg-type]
        worker_id="worker-1",
        primary_index=_FakeDeleteIndex("primary", events),  # type: ignore[arg-type]
        fallback_index=_FakeDeleteIndex("fallback", events),  # type: ignore[arg-type]
        graph_repository=_FakeDeleteGraph(events),  # type: ignore[arg-type]
    )

    assert worker.run_once() is True
    assert events == [
        "primary:doc-1",
        "fallback:doc-1",
        "graph:doc-1",
        "postgres:doc-1:tenant-a",
    ]
    assert repository.completed == ("job-1", "worker-1", "doc-1")


def test_worker_dispatches_staged_reindex_job() -> None:
    repository = _FakeRepository()
    repository.job.update(
        {
            "job_type": "reindex",
            "document_id": "logical-doc",
            "target_version_id": "version-2",
            "version_number": 2,
            "metadata": {"tenant_id": "tenant-a"},
        }
    )
    pipeline = _FakePipeline()
    worker = IngestionWorker(
        repository=repository,  # type: ignore[arg-type]
        pipeline=pipeline,  # type: ignore[arg-type]
        worker_id="worker-1",
    )

    assert worker.run_once() is True
    assert pipeline.reindex_args == {
        "logical_document_id": "logical-doc",
        "target_version_id": "version-2",
        "version_number": 2,
    }
    assert pipeline.source_bytes == b"document bytes"
    assert repository.completed == ("job-1", "worker-1", "version-2")
