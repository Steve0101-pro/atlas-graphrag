from __future__ import annotations

import os
import time
import uuid

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_STORE_INTEGRATION") != "1",
    reason="Set RUN_LIVE_STORE_INTEGRATION=1 to use the configured external stores.",
)


class _DeterministicEmbedder:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.25, *([0.0] * (self.dimension - 1))] for _ in texts]


def test_confirmed_orphan_cleanup_rechecks_postgres_and_records_audit() -> None:
    import psycopg
    from pinecone import Pinecone

    from app.core.config import settings
    from app.db.pinecone_child_index import PineconeChildIndex
    from app.db.repositories.postgres_repository import PostgresRepository
    from app.workers.reconciliation import StoreReconciler

    suffix = uuid.uuid4().hex
    vector_id = f"integration-orphan-{suffix}"
    document_id = f"integration-missing-document-{suffix}"
    requested_by = f"integration-test-{suffix}"
    client = Pinecone(api_key=settings.pinecone_api_key)
    configured_indexes = set(client.list_indexes().names())
    required_indexes = {
        settings.pinecone_index_name,
        settings.pinecone_fallback_index_name,
    }
    if not required_indexes.issubset(configured_indexes):
        pytest.fail("Configured primary/recovery Pinecone indexes must already exist.")

    primary = PineconeChildIndex(
        index_name=settings.pinecone_index_name,
        dimension=settings.embed_dim,
        client=client,
    )
    fallback = PineconeChildIndex(
        index_name=settings.pinecone_fallback_index_name,
        dimension=settings.pinecone_fallback_dimension,
        client=client,
    )
    postgres = PostgresRepository()
    reconciler = StoreReconciler(
        postgres_repository=postgres,
        primary_index=primary,
        fallback_index=fallback,
    )
    children = [
        {
            "child_id": vector_id,
            "document_id": document_id,
            "parent_id": f"{document_id}:parent:0",
            "metadata": {"tenant_id": f"integration-{suffix}"},
        }
    ]
    primary_embedding = _DeterministicEmbedder(settings.embed_dim).embed_texts(
        ["temporary orphan fixture"]
    )
    fallback_embedding = _DeterministicEmbedder(
        settings.pinecone_fallback_dimension
    ).embed_texts(["temporary orphan fixture"])
    cleanup_job_ids: list[str] = []

    def wait_for_vector(
        index: PineconeChildIndex,
        *,
        present: bool,
        timeout_seconds: float = 60,
    ) -> None:
        deadline = time.monotonic() + timeout_seconds
        while True:
            missing = index.missing_vector_ids([vector_id])
            if bool(missing) == (not present):
                return
            if time.monotonic() >= deadline:
                raise AssertionError(
                    f"Timed out waiting for fixture vector to become "
                    f"{'visible' if present else 'absent'} in {index.index_name}."
                )
            time.sleep(1)

    try:
        primary.upsert_vectors(children, primary_embedding)
        fallback.upsert_vectors(children, fallback_embedding)
        for index in (primary, fallback):
            wait_for_vector(index, present=True)

        for role, index in (("primary", primary), ("fallback", fallback)):
            report = reconciler.scan_orphan_vectors(
                role,
                prefix=vector_id,
            )["indexes_scanned"][0]
            assert report["candidate_count"] == 1
            candidate = report["candidates"][0]
            assert candidate["vector_id"] == vector_id
            assert candidate["document_id"] == document_id
            assert candidate["version_id"] == document_id
            assert candidate["reason"] == "no_postgres_child_document_or_pending_job"
            assert candidate["verified"] is True

            dry_run = reconciler.inspect_orphan_vector(role, vector_id)
            assert dry_run["eligible"] is True
            assert dry_run["reason"] == candidate["reason"]
            wait_for_vector(index, present=True)

            result = reconciler.delete_orphan_vector(
                role,
                vector_id,
                requested_by=requested_by,
                confirmed=True,
            )
            assert result["status"] == "succeeded"
            cleanup_job_ids.append(str(result["job_id"]))
            wait_for_vector(index, present=False)

        for job_id in cleanup_job_ids:
            job = postgres.get_orphan_vector_cleanup_job(job_id)
            assert job is not None
            assert job["status"] == "succeeded"
            assert job["attempt_count"] == 1
            assert job["vector_id"] == vector_id
            assert job["requested_by"] == requested_by
    finally:
        cleanup_errors: list[Exception] = []
        for index in (primary, fallback):
            try:
                index.delete_vector_id(vector_id)
            except Exception as exc:
                cleanup_errors.append(exc)
        try:
            with psycopg.connect(settings.database_url) as connection:
                connection.execute(
                    """
                    DELETE FROM orphan_vector_cleanup_jobs
                    WHERE vector_id = %s AND requested_by = %s
                    """,
                    (vector_id, requested_by),
                )
        except Exception as exc:
            cleanup_errors.append(exc)
        if cleanup_errors:
            raise RuntimeError(
                f"Could not completely remove orphan-vector fixture {suffix}."
            ) from cleanup_errors[0]
