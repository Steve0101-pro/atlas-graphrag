from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest

from app.db.pinecone_child_index import PineconeChildIndex
from app.db.repositories.graph_repository import GraphRepository
from app.db.repositories.postgres_repository import PostgresRepository


class _FakeCursor:
    def __init__(self, connection: "_FakeConnection") -> None:
        self.connection = connection
        self.rowcount = 1

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def execute(self, query: str, params: tuple[Any, ...] | None = None) -> None:
        self.connection.statements.append((query, params))

    def fetchall(self) -> list[tuple[Any, ...]]:
        if self.connection.fetchall_values:
            return self.connection.fetchall_values.pop(0)
        return self.connection.fetchall_value

    def fetchone(self) -> tuple[Any, ...] | None:
        if self.connection.fetchone_values:
            return self.connection.fetchone_values.pop(0)
        return self.connection.fetchone_value


class _FakeConnection:
    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple[Any, ...] | None]] = []
        self.fetchall_value: list[tuple[Any, ...]] = []
        self.fetchall_values: list[list[tuple[Any, ...]]] = []
        self.fetchone_value: tuple[Any, ...] | None = None
        self.fetchone_values: list[tuple[Any, ...] | None] = []

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def execute(self, query: str, params: tuple[Any, ...] | None = None) -> _FakeCursor:
        cursor = _FakeCursor(self)
        cursor.execute(query, params)
        return cursor

    @contextmanager
    def transaction(self):
        yield self


class _FakePool:
    def __init__(self) -> None:
        self.connection_value = _FakeConnection()
        self.open_calls: list[dict[str, Any]] = []
        self.close_calls = 0

    def open(self, **kwargs: Any) -> None:
        self.open_calls.append(kwargs)

    def close(self) -> None:
        self.close_calls += 1

    @contextmanager
    def connection(self):
        yield self.connection_value


def test_postgres_owned_pool_is_closed_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _FakePool()
    monkeypatch.setattr(
        "app.db.repositories.postgres_repository.ConnectionPool",
        lambda **_kwargs: pool,
    )
    repository = PostgresRepository(database_url="postgresql://test")

    repository._ensure_schema()
    repository.close()

    assert pool.open_calls == [{"wait": False}]
    assert pool.close_calls == 1


def test_postgres_persists_original_document_and_parent_child_records() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    document = {
        "document_id": "doc-1",
        "title": "Title",
        "source_path": "source.pdf",
        "mime_type": "application/pdf",
        "content": "Extracted text",
        "metadata": {"tenant_id": "tenant-a"},
        "content_hash": "a" * 64,
    }
    parent = {
        "parent_id": "doc-1:parent:0",
        "parent_index": 0,
        "text": "Parent",
        "metadata": {"source_spans": []},
    }
    child = {
        "child_id": "doc-1:child:0",
        "chunk_index": 0,
        "parent_id": parent["parent_id"],
        "text": "Child",
        "metadata": {"tenant_id": "tenant-a", "page_numbers": [2]},
    }

    assert repository.persist_ingestion(document, b"%PDF-raw", [parent], [child]) is True

    statements = pool.connection_value.statements
    inserts = [statement for statement in statements if "INSERT INTO" in statement[0]]
    assert len(inserts) == 3
    document_insert = inserts[0][1]
    assert document_insert is not None
    assert document_insert[5] == b"%PDF-raw"
    assert any("DELETE FROM parent_chunks" in query for query, _ in statements)
    assert sum("CREATE TABLE IF NOT EXISTS" in query for query, _ in statements) == 6
    assert any("CREATE TABLE IF NOT EXISTS query_review_shadow_events" in query
               for query, _ in statements)
    assert any("CREATE UNIQUE INDEX IF NOT EXISTS documents_tenant_content_hash_idx" in query
               for query, _ in statements)
    assert any("SELECT pg_advisory_xact_lock" in query for query, _ in statements)


def test_postgres_content_hash_lookup_and_completion_update() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    pool.connection_value.fetchone_value = (
        "doc-1",
        "Title",
        "source.pdf",
        "a" * 64,
        True,
        "active",
        "logical-doc",
        1,
        2,
        5,
    )

    document = repository.find_document_by_content_hash("tenant-a", "a" * 64)

    assert document == {
        "document_id": "doc-1",
        "title": "Title",
        "source_path": "source.pdf",
        "content_hash": "a" * 64,
        "indexing_complete": True,
        "status": "active",
        "logical_document_id": "logical-doc",
        "version_number": 1,
        "parent_count": 2,
        "chunk_count": 5,
    }
    assert pool.connection_value.statements[-1][1] == ("tenant-a", "a" * 64)

    pool.connection_value.fetchone_value = ("doc-1",)
    repository.mark_ingestion_complete("doc-1", "a" * 64)
    assert pool.connection_value.statements[-1][1] == ("doc-1", "a" * 64, "a" * 64)


def test_postgres_persists_and_claims_retryable_ingestion_jobs() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    timestamp = "2026-01-01T00:00:00Z"
    pool.connection_value.fetchone_value = (
        "job-1",
        "pending",
        0,
        5,
        timestamp,
        None,
        None,
        timestamp,
        timestamp,
    )

    job = repository.enqueue_ingestion_job(
        "policy.pdf",
        b"source",
        {"original_filename": "policy.pdf"},
    )

    assert job["status"] == "pending"
    assert job["max_attempts"] == 5
    enqueue_query, enqueue_params = pool.connection_value.statements[-1]
    assert "INSERT INTO ingestion_jobs" in enqueue_query
    assert enqueue_params is not None
    assert enqueue_params[1:3] == ("policy.pdf", b"source")
    assert enqueue_params[4] == 5

    pool.connection_value.fetchone_value = (
        "job-1",
        "ingest",
        None,
        "policy.pdf",
        b"source",
        {"original_filename": "policy.pdf"},
        1,
        5,
        None,
        None,
    )
    claimed = repository.claim_next_ingestion_job("worker-1")

    assert claimed == {
        "job_id": "job-1",
        "job_type": "ingest",
        "document_id": None,
        "source_filename": "policy.pdf",
        "source_bytes": b"source",
        "metadata": {"original_filename": "policy.pdf"},
        "attempt_count": 1,
        "max_attempts": 5,
        "target_version_id": None,
        "version_number": None,
        "worker_id": "worker-1",
    }
    claim_query, claim_params = pool.connection_value.statements[-1]
    assert "FOR UPDATE SKIP LOCKED" in claim_query
    assert claim_params == ("worker-1",)

    pool.connection_value.fetchone_value = ("job-1",)
    repository.fail_ingestion_job("job-1", "worker-1", "temporary failure", 2)
    fail_query, fail_params = pool.connection_value.statements[-1]
    assert "WHEN attempt_count >= max_attempts THEN 'failed'" in fail_query
    assert fail_params == (2, "temporary failure", "job-1", "worker-1")

    pool.connection_value.fetchone_value = (
        "job-1",
        "pending",
        0,
        5,
        timestamp,
        None,
        None,
        timestamp,
        timestamp,
    )
    repository.retry_ingestion_job("job-1")
    retry_query, retry_params = pool.connection_value.statements[-1]
    assert "WHERE job_id = %s AND status = 'failed'" in retry_query
    assert retry_params == ("job-1",)


def test_ingestion_job_reads_and_retries_are_tenant_scoped() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    timestamp = "2026-01-01T00:00:00Z"
    pool.connection_value.fetchone_value = (
        "job-1",
        "pending",
        0,
        5,
        timestamp,
        None,
        None,
        timestamp,
        timestamp,
    )

    assert repository.get_ingestion_job("job-1", tenant_id="org_tenant-a") is not None
    status_query, status_params = pool.connection_value.statements[-1]
    assert "AND tenant_id = %s" in status_query
    assert status_params == ("job-1", "org_tenant-a")

    pool.connection_value.fetchone_value = (
        "job-1",
        "pending",
        0,
        5,
        timestamp,
        None,
        None,
        timestamp,
        timestamp,
    )
    repository.retry_ingestion_job("job-1", tenant_id="org_tenant-a")
    retry_query, retry_params = pool.connection_value.statements[-1]
    assert "AND tenant_id = %s" in retry_query
    assert retry_params == ("job-1", "org_tenant-a")


def test_tenant_migration_updates_postgres_records_in_one_transaction() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    connection = pool.connection_value
    connection.fetchone_values = [(0,), (0,)]
    connection.fetchall_values = [[], [("doc-1",)]]

    updated = repository.migrate_tenant_data(
        "default",
        "org_target",
        expected_document_ids={"doc-1"},
    )

    assert updated == {
        "documents": 1,
        "parents": 1,
        "children": 1,
        "ingestion_jobs": 1,
        "shadow_review_events": 1,
    }
    queries = [query for query, _ in connection.statements]
    assert any("LOCK TABLE documents, ingestion_jobs" in query for query in queries)
    assert any("UPDATE documents SET tenant_id = %s" in query for query in queries)
    assert any("UPDATE parent_chunks SET metadata" in query for query in queries)
    assert any("UPDATE child_chunks SET metadata" in query for query in queries)
    assert any("UPDATE ingestion_jobs" in query for query in queries)
    assert any("UPDATE query_review_shadow_events" in query for query in queries)


def test_tenant_migration_stops_if_document_set_changes() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    connection = pool.connection_value
    connection.fetchone_values = [(0,), (0,)]
    connection.fetchall_values = [[], [("doc-1",)]]

    with pytest.raises(RuntimeError, match="document set changed"):
        repository.migrate_tenant_data(
            "default",
            "org_target",
            expected_document_ids={"doc-2"},
        )

    assert not any(
        "UPDATE documents SET tenant_id" in query
        for query, _ in connection.statements
    )


def test_postgres_tombstones_documents_before_queueing_deletion() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    timestamp = "2026-01-01T00:00:00Z"
    pool.connection_value.fetchone_values = [
        ("doc-1", "logical-doc"),
        None,
        ("doc-1",),
        None,
        (
            "job-1",
            "pending",
            0,
            5,
            timestamp,
            None,
            "doc-1",
            timestamp,
            timestamp,
        ),
    ]

    job = repository.request_document_deletion("doc-1", "tenant-a")

    assert job is not None
    assert job["job_id"] == "job-1"
    statements = pool.connection_value.statements
    tombstone_query, tombstone_params = next(
        statement
        for statement in statements
        if "SET status = 'deleting'" in statement[0]
    )
    queue_query, queue_params = next(
        statement for statement in statements if "INSERT INTO ingestion_jobs" in statement[0]
    )
    assert "SET status = 'deleting'" in tombstone_query
    assert tombstone_params == ("logical-doc", "tenant-a")
    assert "job_type, document_id, tenant_id" in queue_query
    assert queue_params is not None
    assert queue_params[1:3] == ("doc-1", "tenant-a")
    assert queue_params[3] == b""

    pool.connection_value.fetchone_value = ("doc-1",)
    repository.delete_document("doc-1", "tenant-a")
    delete_query, delete_params = statements[-1]
    assert "status = 'deleting'" in delete_query
    assert delete_params == ("doc-1", "tenant-a")

    pool.connection_value.fetchall_value = [("doc-active",)]
    assert repository.list_active_document_ids("tenant-a") == {"doc-active"}
    active_query, active_params = statements[-1]
    assert "status = 'active'" in active_query
    assert active_params == ("tenant-a",)

    pool.connection_value.fetchall_value = []
    repository.list_document_children("doc-1")
    children_query, children_params = statements[-1]
    assert "d.status = 'active'" in children_query
    assert children_params == ("doc-1",)


def test_postgres_queues_reindex_with_stable_target_version() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    timestamp = "2026-01-01T00:00:00Z"
    pool.connection_value.fetchone_values = [
        ("version-1", "logical-doc", 1, "source.pdf", b"source", {"tenant_id": "tenant-a"}),
        None,
        (
            "job-1",
            "pending",
            0,
            5,
            timestamp,
            None,
            "logical-doc",
            timestamp,
            timestamp,
        ),
    ]

    job = repository.request_document_reindex("logical-doc", "tenant-a")

    assert job is not None
    assert job["job_id"] == "job-1"
    assert job["target_version_id"]
    assert job["version_number"] == 2
    insert_query, insert_params = pool.connection_value.statements[-1]
    assert "VALUES (%s, 'reindex'" in insert_query
    assert insert_params is not None
    assert insert_params[1:6] == (
        "logical-doc",
        "tenant-a",
        job["target_version_id"],
        2,
        "source.pdf",
    )


def test_postgres_retries_reindex_only_while_logical_document_is_active() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    timestamp = "2026-01-01T00:00:00Z"
    pool.connection_value.fetchone_values = [
        ("job-1", "pending", 0, 5, timestamp, None, "logical-doc", timestamp, timestamp),
        ("version-2", 2),
    ]

    job = repository.retry_document_reindex_job("job-1")

    assert job is not None
    assert job["target_version_id"] == "version-2"
    assert job["version_number"] == 2
    retry_query, retry_params = pool.connection_value.statements[-2]
    assert "d.logical_document_id = ingestion_jobs.document_id" in retry_query
    assert "d.is_active = TRUE" in retry_query
    assert retry_params == ("job-1",)


def test_postgres_activation_switches_version_and_queues_old_cleanup() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    pool.connection_value.fetchone_values = [
        ("tenant-a", "logical-doc", True, False, "active", "a" * 64),
        ("version-2",),
        None,
    ]
    pool.connection_value.fetchall_values = [[], [("version-1",)]]

    old_versions = repository.activate_document_version("logical-doc", "version-2")

    assert old_versions == ["version-1"]
    statements = pool.connection_value.statements
    deactivation = next(query for query, _ in statements if "SET status = 'deleting'" in query)
    activation = next(query for query, _ in statements if "SET is_active = TRUE" in query)
    cleanup_insert, cleanup_params = next(
        statement
        for statement in statements
        if "INSERT INTO ingestion_jobs" in statement[0]
    )
    assert "is_active = FALSE" in deactivation
    assert "indexing_complete = TRUE" in activation
    assert "VALUES (%s, 'delete'" in cleanup_insert
    assert cleanup_params is not None
    assert cleanup_params[1:3] == ("version-1", "tenant-a")


def test_postgres_lists_active_document_parents_for_graph_rebuild() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    pool.connection_value.fetchall_values = [
        [],
        [("parent-1", "doc-1", 0, "Parent text", {"heading_path": ["Section"]})],
    ]

    parents = repository.list_document_parents("doc-1")

    assert parents == [
        {
            "parent_id": "parent-1",
            "document_id": "doc-1",
            "parent_index": 0,
            "text": "Parent text",
            "metadata": {"heading_path": ["Section"]},
        }
    ]
    query, params = pool.connection_value.statements[-1]
    assert "d.indexing_complete = TRUE AND d.is_active = TRUE" in query
    assert "ORDER BY p.parent_index" in query
    assert params == ("doc-1",)


def test_postgres_reads_active_document_content_for_graph_reconciliation() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    pool.connection_value.fetchone_value = ("Document content",)

    assert repository.get_document_content("doc-1") == "Document content"
    query, params = pool.connection_value.statements[-1]
    assert "indexing_complete = TRUE AND is_active = TRUE" in query
    assert params == ("doc-1",)


def test_postgres_checks_child_ids_across_all_document_versions() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    pool.connection_value.fetchall_values = [[], [("child-1",)]]

    assert repository.find_existing_child_ids(["child-1", "orphan"]) == {"child-1"}
    query, params = pool.connection_value.statements[-1]
    assert "FROM child_chunks WHERE child_id = ANY(%s)" in query
    assert params == (["child-1", "orphan"],)


def test_postgres_classifies_vectors_only_after_checking_every_version_and_job() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    pool.connection_value.fetchall_values = [
        [],
        [
            ("child-1", "doc-active", "logical-a", 2, "active", True, True, "doc-active", False),
            ("orphan-staged", "doc-staged", "logical-b", 3, "active", False, False, None, False),
            ("orphan-deleting", "doc-deleting", "logical-c", 1, "deleting", False, True, None, False),
            ("orphan-job", "doc-pending", None, None, None, None, None, None, True),
            ("orphan-safe", "gone-doc", None, None, None, None, None, None, False),
        ],
    ]

    classifications = repository.classify_orphan_vector_candidates(
        [
            {"vector_id": "child-1", "document_id": "doc-active"},
            {"vector_id": "orphan-staged", "document_id": "doc-staged"},
            {"vector_id": "orphan-deleting", "document_id": "doc-deleting"},
            {"vector_id": "orphan-job", "document_id": "doc-pending"},
            {"vector_id": "orphan-safe", "document_id": "gone-doc"},
        ]
    )

    assert [item["eligible"] for item in classifications] == [
        False,
        False,
        False,
        False,
        True,
    ]
    assert classifications[1]["reason"] == "document_version_exists_in_postgres"
    assert classifications[2]["reason"] == "document_version_exists_in_postgres"
    assert classifications[3]["reason"] == "ingestion_job_pending_running_or_failed"
    assert classifications[4]["reason"] == "no_postgres_child_document_or_pending_job"
    query, params = pool.connection_value.statements[-1]
    assert "LEFT JOIN documents d ON d.document_id = c.document_id" in query
    assert "LEFT JOIN child_chunks child ON child.child_id = c.vector_id" in query
    assert "job.status IN ('pending', 'running', 'failed')" in query
    assert params == (
        ["child-1", "orphan-staged", "orphan-deleting", "orphan-job", "orphan-safe"],
        ["doc-active", "doc-staged", "doc-deleting", "doc-pending", "gone-doc"],
    )


def test_postgres_records_orphan_vector_cleanup_audit_and_claim() -> None:
    pool = _FakePool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    pool.connection_value.fetchone_value = (
        "job-1", "primary", "vector-1", "doc-1", "doc-1",
        "no_postgres_child_document_or_pending_job", "pending", 0, None, None,
        "operator", "created", "updated",
    )
    candidate = {
        "eligible": True,
        "verified": True,
        "vector_id": "vector-1",
        "document_id": "doc-1",
        "version_id": "doc-1",
        "reason": "no_postgres_child_document_or_pending_job",
    }

    job = repository.enqueue_orphan_vector_cleanup("primary", candidate, "operator")

    assert job["job_id"] == "job-1"
    assert job["status"] == "pending"
    insert_query, insert_params = pool.connection_value.statements[-1]
    assert "INSERT INTO orphan_vector_cleanup_jobs" in insert_query
    assert "ON CONFLICT (index_name, vector_id)" in insert_query
    assert insert_params[1:7] == (
        "primary",
        "vector-1",
        "doc-1",
        "doc-1",
        "no_postgres_child_document_or_pending_job",
        "operator",
    )

    pool.connection_value.fetchone_value = (
        "job-1", "primary", "vector-1", "doc-1", "doc-1",
        "no_postgres_child_document_or_pending_job", "running", 1, None, "locked",
        "operator", "created", "updated",
    )
    claimed = repository.claim_orphan_vector_cleanup_job("job-1")

    assert claimed is not None
    assert claimed["status"] == "running"
    claim_query, claim_params = pool.connection_value.statements[-1]
    assert "attempt_count = attempt_count + 1" in claim_query
    assert "locked_at < NOW() - INTERVAL '5 minutes'" in claim_query
    assert claim_params == ("job-1",)


class _FakePineconeIndex:
    def __init__(self) -> None:
        self.deleted: list[dict[str, Any]] = []
        self.upserted: list[dict[str, Any]] = []
        self.query_args: dict[str, Any] | None = None
        self.available_ids = {"child-1"}
        self.listed_pages: list[list[str]] = []
        self.list_args: dict[str, Any] | None = None
        self.vector_metadata = {"child-1": {"document_id": "doc-1"}}
        self.updated_metadata: list[dict[str, Any]] = []

    def delete(self, **kwargs: Any) -> None:
        self.deleted.append(kwargs)
        if "ids" in kwargs:
            self.available_ids.difference_update(kwargs["ids"])

    def upsert(self, **kwargs: Any) -> None:
        self.upserted.extend(kwargs["vectors"])

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.query_args = kwargs
        return {"matches": [{"id": "child-1", "score": 0.9, "metadata": {"tenant_id": "t"}}]}

    def fetch(self, ids: list[str], **_: Any) -> dict[str, Any]:
        return {
            "vectors": {
                vector_id: {"metadata": self.vector_metadata.get(vector_id, {})}
                for vector_id in ids
                if vector_id in self.available_ids
            }
        }

    def update(self, **kwargs: Any) -> None:
        self.updated_metadata.append(kwargs)

    def list(self, **kwargs: Any) -> Any:
        self.list_args = kwargs
        return iter(self.listed_pages)

    def describe_index_stats(self) -> dict[str, Any]:
        return {"namespaces": {"": {"vector_count": 1}}}


class _EmptyFakePineconeIndex(_FakePineconeIndex):
    def describe_index_stats(self) -> dict[str, Any]:
        return {"namespaces": {}}


class _FakeIndexList:
    def names(self) -> list[str]:
        return ["children"]


class _FakePineconeClient:
    def __init__(self, index: _FakePineconeIndex) -> None:
        self.index = index

    def list_indexes(self) -> _FakeIndexList:
        return _FakeIndexList()

    def describe_index(self, _: str) -> dict[str, int]:
        return {"dimension": 2}

    def Index(self, _: str) -> _FakePineconeIndex:
        return self.index


def test_pinecone_child_index_upserts_and_filters_child_vectors() -> None:
    index = _FakePineconeIndex()
    vector_index = PineconeChildIndex(
        index_name="children",
        dimension=2,
        client=_FakePineconeClient(index),
    )
    child = {
        "child_id": "child-1",
        "document_id": "doc-1",
        "parent_id": "parent-1",
        "heading_path": ["Section"],
        "page_numbers": [1],
        "metadata": {"tenant_id": "tenant-a"},
    }

    vector_index.replace_document_vectors("doc-1", [child], [[0.1, 0.2]])
    matches = vector_index.search([0.3, 0.4], top_k=5, tenant_id="tenant-a")

    assert index.deleted == [{"filter": {"document_id": {"$eq": "doc-1"}}}]
    assert index.upserted[0]["id"] == "child-1"
    assert index.upserted[0]["metadata"]["parent_id"] == "parent-1"
    assert index.query_args is not None
    assert index.query_args["filter"] == {"tenant_id": {"$eq": "tenant-a"}}
    assert matches[0]["child_id"] == "child-1"
    assert matches[0]["score"] == 0.9


def test_pinecone_upsert_missing_vectors_does_not_delete_existing_vectors() -> None:
    index = _FakePineconeIndex()
    vector_index = PineconeChildIndex(
        index_name="children",
        dimension=2,
        client=_FakePineconeClient(index),
    )
    child = {
        "child_id": "child-2",
        "document_id": "doc-1",
        "parent_id": "parent-1",
        "metadata": {"tenant_id": "tenant-a"},
    }

    vector_index.upsert_vectors([child], [[0.3, 0.4]])

    assert index.deleted == []
    assert index.upserted[0]["id"] == "child-2"


def test_pinecone_lists_all_ids_in_bounded_pages() -> None:
    index = _FakePineconeIndex()
    index.listed_pages = [["child-1", "child-2"], ["child-3"]]
    vector_index = PineconeChildIndex(
        index_name="children",
        dimension=2,
        client=_FakePineconeClient(index),
    )

    assert list(vector_index.iter_vector_id_batches(batch_size=2, prefix="child-")) == [
        ["child-1", "child-2"],
        ["child-3"],
    ]
    assert index.list_args == {"namespace": "", "limit": 2, "prefix": "child-"}
    with pytest.raises(ValueError, match="between 1 and 100"):
        list(vector_index.iter_vector_id_batches(batch_size=101))


def test_pinecone_fetches_vector_metadata_and_deletes_only_requested_id() -> None:
    index = _FakePineconeIndex()
    vector_index = PineconeChildIndex(
        index_name="children",
        dimension=2,
        client=_FakePineconeClient(index),
    )

    records = vector_index.fetch_vector_records(["child-1", "missing"])
    vector_index.delete_vector_id("child-1")

    assert records == [
        {
            "vector_id": "child-1",
            "document_id": "doc-1",
            "version_id": "doc-1",
            "metadata": {"document_id": "doc-1"},
        }
    ]
    assert index.deleted == [{"ids": ["child-1"], "namespace": ""}]
    assert index.available_ids == set()


def test_pinecone_child_index_skips_delete_for_empty_default_namespace() -> None:
    index = _EmptyFakePineconeIndex()
    vector_index = PineconeChildIndex(
        index_name="children",
        dimension=2,
        client=_FakePineconeClient(index),
    )
    child = {
        "child_id": "child-1",
        "document_id": "doc-1",
        "parent_id": "parent-1",
        "heading_path": [],
        "page_numbers": [1],
        "metadata": {"tenant_id": "tenant-a"},
    }

    vector_index.replace_document_vectors("doc-1", [child], [[0.1, 0.2]])

    assert index.deleted == []
    assert index.upserted[0]["id"] == "child-1"


def test_pinecone_reports_missing_vectors_and_deletes_document_vectors() -> None:
    index = _FakePineconeIndex()
    vector_index = PineconeChildIndex(
        index_name="children",
        dimension=2,
        client=_FakePineconeClient(index),
    )

    assert vector_index.missing_vector_ids(["child-1", "child-2"]) == ["child-2"]
    vector_index.delete_document_vectors("doc-1")
    assert index.deleted == [{"filter": {"document_id": {"$eq": "doc-1"}}}]


def test_pinecone_updates_tenant_metadata_for_specific_vectors() -> None:
    index = _FakePineconeIndex()
    vector_index = PineconeChildIndex(
        index_name="children",
        dimension=2,
        client=_FakePineconeClient(index),
    )

    vector_index.update_vector_tenant(["child-1"], "org_target")

    assert index.updated_metadata == [
        {
            "id": "child-1",
            "set_metadata": {"tenant_id": "org_target"},
            "namespace": "",
        }
    ]


class _FakeGraph:
    def __init__(self) -> None:
        self.queries: list[tuple[str, dict[str, Any] | None]] = []
        self.read_result: list[list[Any]] = [[{"name": "Entity", "tenant_id": "tenant-a"}]]

    def query(self, query: str, params: dict[str, Any] | None = None) -> None:
        self.queries.append((query, params))

    def ro_query(self, query: str, params: dict[str, Any] | None = None) -> Any:
        self.queries.append((query, params))

        class Result:
            def __init__(self, result_set: list[list[Any]]) -> None:
                self.result_set = result_set

        return Result(self.read_result)


def test_falkordb_graph_persists_chunk_hierarchy_and_tenant_scope() -> None:
    graph = _FakeGraph()
    repository = GraphRepository(graph=graph)
    repository.replace_document_graph(
        {"document_id": "doc-1", "metadata": {"tenant_id": "tenant-a"}},
        [
            {
                "parent_id": "parent-1",
                "parent_index": 0,
                "text": "parent",
                "metadata": {},
            }
        ],
        [
            {
                "child_id": "child-1",
                "parent_id": "parent-1",
                "document_id": "doc-1",
                "chunk_index": 0,
                "text": "child",
                "metadata": {},
            }
        ],
        [{"name": "Entity", "type": "concept", "label": "topic"}],
        [{"source": "Entity", "relation": "related_to", "target": "Other"}],
    )

    queries = [query for query, _ in graph.queries]
    assert any("DETACH DELETE" in query for query in queries)
    assert any("HAS_PARENT" in query for query in queries)
    assert any("HAS_CHILD" in query for query in queries)
    assert any("HAS_ENTITY" in query for query in queries)
    assert any("RELATED_TO" in query for query in queries)
    assert repository.list_entities("tenant-a") == [
        {"name": "Entity", "tenant_id": "tenant-a"}
    ]


def test_falkordb_graph_migrates_document_nodes_to_target_tenant() -> None:
    graph = _FakeGraph()
    repository = GraphRepository(graph=graph)

    repository.update_document_tenant(
        ["doc-1"],
        source_tenant="default",
        target_tenant="org_target",
    )

    query, params = graph.queries[-1]
    assert "n.tenant_id = $source_tenant" in query
    assert params == {
        "document_ids": ["doc-1"],
        "source_tenant": "default",
        "target_tenant": "org_target",
    }


def test_falkordb_graph_can_be_filtered_to_active_documents_and_deleted() -> None:
    graph = _FakeGraph()
    repository = GraphRepository(graph=graph)
    graph.read_result = [[1, 2, 3, 4, 5]]

    assert repository.get_document_graph_counts("doc-1") == {
        "document_count": 1,
        "parent_count": 2,
        "child_count": 3,
        "entity_count": 4,
        "relation_count": 5,
    }
    repository.delete_document_graph("doc-1")
    assert "DETACH DELETE" in graph.queries[-1][0]

    graph.read_result = [[{"name": "Entity", "document_id": "doc-1"}]]
    entities = repository.list_entities("tenant-a", active_document_ids={"doc-1"})
    assert entities == [{"name": "Entity", "document_id": "doc-1"}]
    query, params = graph.queries[-1]
    assert "e.document_id IN $active_document_ids" in query
    assert params == {"tenant_id": "tenant-a", "active_document_ids": ["doc-1"]}

    graph.read_result = []
    assert repository.list_relations("tenant-a", active_document_ids=set()) == []


def test_falkordb_compares_graph_node_and_relationship_identities_read_only() -> None:
    class _SnapshotGraph(_FakeGraph):
        def __init__(self) -> None:
            super().__init__()
            self.read_results = [
                [[{
                    "id": "doc-1",
                    "document_id": "doc-1",
                    "title": "Title",
                    "source_path": "source.pdf",
                    "mime_type": "application/pdf",
                    "tenant_id": "tenant-a",
                }]],
                [[{
                    "id": "parent-1",
                    "document_id": "doc-1",
                    "parent_index": 0,
                    "metadata_json": "{}",
                    "tenant_id": "tenant-a",
                }]],
                [[{
                    "id": "child-1",
                    "document_id": "doc-1",
                    "child_index": 0,
                    "metadata_json": "{}",
                    "tenant_id": "tenant-a",
                }]],
                [[{
                    "id": GraphRepository._entity_id("doc-1", "Security"),
                    "document_id": "doc-1",
                    "name": "Security",
                    "type": "entity",
                    "label": "concept",
                    "tenant_id": "tenant-a",
                }], [{
                    "id": GraphRepository._entity_id("doc-1", "policy"),
                    "document_id": "doc-1",
                    "name": "policy",
                    "tenant_id": "tenant-a",
                }]],
                [[{
                    "id": "doc-1:relation:0",
                    "document_id": "doc-1",
                    "source": "Security",
                    "relation": "owns",
                    "target": "policy",
                    "tenant_id": "tenant-a",
                }]],
                [["parent-1"]],
                [["parent-1", "child-1"]],
                [[GraphRepository._entity_id("doc-1", "Security")],
                 [GraphRepository._entity_id("doc-1", "policy")]],
                [["doc-1:relation:0"]],
                [["doc-1:relation:0",
                  GraphRepository._entity_id("doc-1", "Security"),
                  GraphRepository._entity_id("doc-1", "policy"),
                  "owns"]],
            ]

        def ro_query(self, query: str, params: dict[str, Any] | None = None) -> Any:
            self.queries.append((query, params))
            result_set = self.read_results.pop(0)

            class Result:
                def __init__(self, rows: list[list[Any]]) -> None:
                    self.result_set = rows

            return Result(result_set)

    graph = _SnapshotGraph()
    repository = GraphRepository(graph=graph)
    report = repository.compare_document_graph_identity(
        {
            "document_id": "doc-1",
            "title": "Title",
            "source_path": "source.pdf",
            "mime_type": "application/pdf",
            "metadata": {"tenant_id": "tenant-a"},
        },
        [{"parent_id": "parent-1", "parent_index": 0, "metadata": {}}],
        [{
            "child_id": "child-1",
            "parent_id": "parent-1",
            "chunk_index": 0,
            "metadata": {},
        }],
        [{"name": "Security", "type": "entity", "label": "concept"}],
        [{"source": "Security", "relation": "owns", "target": "policy"}],
    )

    assert report["consistent"] is True
    assert report["nodes"]["children"]["missing_ids"] == []
    assert report["relationships"]["related_to"]["extra"] == []
    assert len(graph.queries) == 10
    assert all("MATCH" in query and params == {"document_id": "doc-1"}
               for query, params in graph.queries)
