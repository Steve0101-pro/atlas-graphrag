from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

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


class _EmptyGraphExtractor:
    def extract(self, _: str) -> dict[str, list[dict[str, Any]]]:
        return {"entities": [], "relations": []}


def test_staged_reindex_repair_and_cleanup_across_live_stores(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import psycopg
    from pinecone import Pinecone

    from app.core.config import settings
    from app.db.pinecone_child_index import PineconeChildIndex
    from app.db.repositories.graph_repository import GraphRepository
    from app.db.repositories.postgres_repository import PostgresRepository
    from app.ingestion import pipeline as pipeline_module
    from app.ingestion.pipeline import IngestionPipeline
    from app.workers.ingestion_worker import IngestionWorker
    from app.workers.reconciliation import StoreReconciler

    test_suffix = uuid.uuid4().hex
    tenant_id = f"integration-{test_suffix}"
    old_version_id = f"integration-old-{test_suffix}"
    logical_document_id = old_version_id
    new_version_id = f"integration-new-{test_suffix}"
    document_ids = [old_version_id, new_version_id]
    source_path = tmp_path / "source.txt"
    source_path.write_bytes(f"integration source {test_suffix}".encode())

    pinecone_client = Pinecone(api_key=settings.pinecone_api_key)
    configured_indexes = set(pinecone_client.list_indexes().names())
    required_indexes = {
        settings.pinecone_index_name,
        settings.pinecone_fallback_index_name,
    }
    if not required_indexes.issubset(configured_indexes):
        pytest.fail("Configured primary/recovery Pinecone indexes must already exist.")

    primary = PineconeChildIndex(
        index_name=settings.pinecone_index_name,
        dimension=settings.embed_dim,
        client=pinecone_client,
    )
    fallback = PineconeChildIndex(
        index_name=settings.pinecone_fallback_index_name,
        dimension=settings.pinecone_fallback_dimension,
        client=pinecone_client,
    )
    postgres = PostgresRepository()
    graph = GraphRepository()

    def wait_for_vectors(
        index: PineconeChildIndex,
        child_ids: list[str],
        *,
        present: bool,
        timeout_seconds: float = 45,
    ) -> None:
        expected_missing = set() if present else set(child_ids)
        deadline = time.monotonic() + timeout_seconds
        while True:
            missing = set(index.missing_vector_ids(child_ids))
            if missing == expected_missing:
                return
            if time.monotonic() >= deadline:
                raise AssertionError(
                    f"Timed out waiting for vectors to become "
                    f"{'visible' if present else 'absent'}: {sorted(missing)}"
                )
            time.sleep(1)

    def parse_fixture(
        _: str | Path,
        *,
        parser_name: str,
        tenant_id: str,
        acl: Any,
        document_id: str | None,
    ) -> dict[str, Any]:
        assert parser_name == settings.document_parser
        physical_id = document_id or old_version_id
        return {
            "document_id": physical_id,
            "title": f"Integration {test_suffix}",
            "source_path": source_path.name,
            "mime_type": "text/plain",
            "content": f"Temporary integration fixture {test_suffix}.",
            "pages": [
                {
                    "page_number": 1,
                    "text": f"Temporary integration fixture {test_suffix}.",
                }
            ],
            "metadata": {
                "document_id": physical_id,
                "tenant_id": tenant_id,
                "acl": acl or [],
            },
        }

    monkeypatch.setattr(pipeline_module, "parse_document", parse_fixture)
    pipeline = IngestionPipeline(
        postgres_repository=postgres,
        pinecone_index=primary,
        fallback_pinecone_index=fallback,
        graph_repository=graph,
        embedder=_DeterministicEmbedder(settings.embed_dim),  # type: ignore[arg-type]
        fallback_embedder=_DeterministicEmbedder(settings.pinecone_fallback_dimension),  # type: ignore[arg-type]
        graph_extractor=_EmptyGraphExtractor(),  # type: ignore[arg-type]
    )

    try:
        original = pipeline.run(
            source_path,
            metadata={
                "tenant_id": tenant_id,
                "original_filename": source_path.name,
            },
        )
        assert original["document_id"] == old_version_id
        old_children = postgres.list_document_children(old_version_id)
        assert old_children

        old_child_ids = [str(child["child_id"]) for child in old_children]
        wait_for_vectors(primary, old_child_ids, present=True)
        wait_for_vectors(fallback, old_child_ids, present=True)

        activate = postgres.activate_document_version
        activation_checks: list[bool] = []

        def verify_stores_then_activate(logical_id: str, version_id: str) -> list[str]:
            staged_children = postgres.list_document_children(version_id)
            assert staged_children == []
            assert postgres.list_document_children(old_version_id)
            with psycopg.connect(settings.database_url) as connection:
                staged_child_ids = [
                    str(row[0])
                    for row in connection.execute(
                        "SELECT child_id FROM child_chunks WHERE document_id = %s",
                        (version_id,),
                    ).fetchall()
                ]
            assert staged_child_ids
            wait_for_vectors(primary, old_child_ids, present=True)
            wait_for_vectors(primary, staged_child_ids, present=True)
            wait_for_vectors(fallback, old_child_ids, present=True)
            wait_for_vectors(fallback, staged_child_ids, present=True)
            assert graph.get_document_graph_counts(old_version_id)["document_count"] == 1
            assert graph.get_document_graph_counts(version_id)["document_count"] == 1
            staged_document = postgres.get_document(version_id)
            assert staged_document is not None
            assert staged_document["indexing_complete"] is True
            assert staged_document["is_active"] is False
            activation_checks.append(True)
            return activate(logical_id, version_id)

        postgres.activate_document_version = verify_stores_then_activate
        staged = pipeline.run_reindex(
            source_path,
            {
                "tenant_id": tenant_id,
                "original_filename": source_path.name,
            },
            logical_document_id=logical_document_id,
            target_version_id=new_version_id,
            version_number=2,
        )

        assert staged["document_id"] == new_version_id
        assert activation_checks == [True]
        assert postgres.list_active_document_ids(tenant_id) == {new_version_id}
        assert postgres.list_document_children(old_version_id) == []
        new_children = postgres.list_document_children(new_version_id)
        assert new_children
        new_child_ids = [str(child["child_id"]) for child in new_children]
        wait_for_vectors(primary, new_child_ids, present=True)
        wait_for_vectors(fallback, new_child_ids, present=True)
        assert primary.missing_vector_ids(
            new_child_ids
        ) == []
        assert fallback.missing_vector_ids(
            new_child_ids
        ) == []
        assert graph.get_document_graph_counts(new_version_id)["document_count"] == 1

        primary.delete_document_vectors(new_version_id)
        fallback.delete_document_vectors(new_version_id)
        graph.delete_document_graph(new_version_id)
        wait_for_vectors(primary, new_child_ids, present=False)
        wait_for_vectors(fallback, new_child_ids, present=False)
        repairer = StoreReconciler(
            postgres_repository=postgres,
            primary_index=primary,
            fallback_index=fallback,
            graph_repository=graph,
            primary_embedder=_DeterministicEmbedder(settings.embed_dim),  # type: ignore[arg-type]
            fallback_embedder=_DeterministicEmbedder(
                settings.pinecone_fallback_dimension
            ),  # type: ignore[arg-type]
            graph_extractor=_EmptyGraphExtractor(),  # type: ignore[arg-type]
        )
        before_repair = repairer.run(
            document_id=new_version_id,
            check_orphan_vectors=False,
        )
        assert before_repair["issue_count"] == 1
        assert before_repair["issues"][0]["primary_missing_vector_count"] == len(
            new_children
        )
        assert before_repair["issues"][0]["fallback_missing_vector_count"] == len(
            new_children
        )
        assert before_repair["issues"][0]["actual_graph_counts"]["document_count"] == 0

        repair = repairer.repair(new_version_id, confirmed=True)
        assert repair["repaired"] == {
            "primary_vector_count": len(new_child_ids),
            "fallback_vector_count": len(new_child_ids),
            "graph_rebuilt": True,
        }
        wait_for_vectors(primary, new_child_ids, present=True)
        wait_for_vectors(fallback, new_child_ids, present=True)
        assert repairer.run(
            document_id=new_version_id,
            check_orphan_vectors=False,
        )["issue_count"] == 0
        assert graph.get_document_graph_counts(new_version_id) == {
            "document_count": 1,
            "parent_count": len(postgres.list_document_parents(new_version_id)),
            "child_count": len(new_children),
            "entity_count": 0,
            "relation_count": 0,
        }

        with psycopg.connect(settings.database_url) as connection:
            cleanup_job = connection.execute(
                """
                SELECT status FROM ingestion_jobs
                WHERE document_id = %s AND job_type = 'delete'
                ORDER BY created_at DESC LIMIT 1
                """,
                (old_version_id,),
            ).fetchone()
        assert cleanup_job is not None
        assert cleanup_job[0] == "pending"

        worker_id = f"integration-worker-{test_suffix}"
        with psycopg.connect(settings.database_url) as connection:
            claimed_job = connection.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'running', worker_id = %s, attempt_count = 1,
                    locked_at = NOW(), updated_at = NOW()
                WHERE document_id = %s AND job_type = 'delete' AND status = 'pending'
                RETURNING job_id
                """,
                (worker_id, old_version_id),
            ).fetchone()
        assert claimed_job is not None
        worker = IngestionWorker(
            repository=postgres,
            pipeline=pipeline,
            worker_id=worker_id,
            primary_index=primary,
            fallback_index=fallback,
            graph_repository=graph,
        )
        worker._process_job(
            {
                "job_id": claimed_job[0],
                "job_type": "delete",
                "document_id": old_version_id,
                "metadata": {"tenant_id": tenant_id},
                "attempt_count": 1,
                "max_attempts": 5,
            }
        )

        completed_cleanup = postgres.get_ingestion_job(str(claimed_job[0]))
        assert completed_cleanup is not None
        assert completed_cleanup["status"] == "succeeded"
        assert postgres.get_document(old_version_id) is None
        wait_for_vectors(primary, old_child_ids, present=False)
        wait_for_vectors(fallback, old_child_ids, present=False)
        assert graph.get_document_graph_counts(old_version_id)["document_count"] == 0
    finally:
        cleanup_errors: list[Exception] = []
        for document_id in document_ids:
            for cleanup in (
                lambda document_id=document_id: primary.delete_document_vectors(document_id),
                lambda document_id=document_id: fallback.delete_document_vectors(document_id),
                lambda document_id=document_id: graph.delete_document_graph(document_id),
            ):
                try:
                    cleanup()
                except Exception as exc:
                    cleanup_errors.append(exc)
        try:
            with psycopg.connect(settings.database_url) as connection:
                connection.execute(
                    """
                    DELETE FROM ingestion_jobs
                    WHERE document_id = ANY(%s) OR target_version_id = ANY(%s)
                    """,
                    ([logical_document_id, *document_ids], document_ids),
                )
                connection.execute(
                    """
                    DELETE FROM documents
                    WHERE logical_document_id = %s AND tenant_id = %s
                    """,
                    (logical_document_id, tenant_id),
                )
        except Exception as exc:
            cleanup_errors.append(exc)
        if cleanup_errors:
            raise RuntimeError(
                f"Could not completely remove integration fixture {test_suffix}."
            ) from cleanup_errors[0]
