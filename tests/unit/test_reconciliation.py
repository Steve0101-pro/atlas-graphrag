from __future__ import annotations

import sys
from typing import Any

from app.workers import document_admin
from app.workers.reconciliation import StoreReconciler


class _FakePostgres:
    def list_documents_for_reconciliation(self) -> list[dict[str, Any]]:
        return [
            {
                "document_id": "doc-1",
                "title": "Title",
                "child_ids": ["child-1", "child-2"],
                "parent_count": 1,
                "child_count": 2,
            }
        ]

    def find_existing_child_ids(self, child_ids: list[str]) -> set[str]:
        return set(child_ids) & {"child-1", "child-2"}

    def get_document_content(self, _: str) -> str:
        return "Security team."

    def classify_orphan_vector_candidates(
        self,
        candidates: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        return [
            {
                **candidate,
                "version_id": candidate["document_id"],
                "logical_document_id": None,
                "version_number": None,
                "document_status": None,
                "is_active": None,
                "indexing_complete": None,
                "reason": (
                    "child_id_exists_in_postgres"
                    if candidate["vector_id"] in {"child-1", "child-2"}
                    else "no_postgres_child_document_or_pending_job"
                ),
                "verified": True,
                "eligible": candidate["vector_id"] not in {"child-1", "child-2"},
            }
            for candidate in candidates
        ]


class _FakeIndex:
    def __init__(
        self,
        missing: list[str],
        listed_pages: list[list[str]] | None = None,
    ) -> None:
        self.missing = missing
        self.listed_pages = listed_pages or []
        self.index_name = "fake-index"

    def missing_vector_ids(self, _: list[str]) -> list[str]:
        return self.missing

    def fetch_vector_records(self, vector_ids: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "vector_id": vector_id,
                "document_id": (
                    "doc-1" if vector_id.startswith("child-") else f"gone-{vector_id}"
                ),
                "version_id": (
                    "doc-1" if vector_id.startswith("child-") else f"gone-{vector_id}"
                ),
                "metadata": {},
            }
            for vector_id in vector_ids
        ]

    def iter_vector_id_batches(self, **_: Any) -> Any:
        return iter(self.listed_pages)

    def delete_vector_id(self, _: str) -> None:
        return None


class _FakeGraph:
    def get_document_graph_counts(self, _: str) -> dict[str, int]:
        return {
            "document_count": 1,
            "parent_count": 1,
            "child_count": 2,
            "entity_count": 1,
            "relation_count": 0,
        }


class _RepairPostgres:
    def __init__(self) -> None:
        self.document = {
            "document_id": "doc-1",
            "title": "Title",
            "content": "The Security team owns access policy.",
            "metadata": {"tenant_id": "tenant-a"},
        }
        self.documents = [
            {
                "document_id": "doc-1",
                "title": "Title",
                "child_ids": ["child-1", "child-2"],
                "parent_count": 1,
                "child_count": 2,
            }
        ]
        self.parents = [
            {
                "parent_id": "parent-1",
                "document_id": "doc-1",
                "parent_index": 0,
                "text": "Parent context",
                "metadata": {},
            }
        ]
        self.children = [
            {
                "child_id": f"child-{index}",
                "document_id": "doc-1",
                "parent_id": "parent-1",
                "chunk_index": index - 1,
                "text": f"Child text {index}",
                "metadata": {"tenant_id": "tenant-a"},
                "heading_path": [],
                "page_numbers": [],
            }
            for index in (1, 2)
        ]

    def list_documents_for_reconciliation(self) -> list[dict[str, Any]]:
        return self.documents

    def get_document_content(self, document_id: str) -> str:
        assert document_id == "doc-1"
        return str(self.document["content"])

    def find_existing_child_ids(self, child_ids: list[str]) -> set[str]:
        known_ids = {str(child["child_id"]) for child in self.children}
        return set(child_ids) & known_ids

    def classify_orphan_vector_candidates(
        self,
        candidates: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        known_ids = {str(child["child_id"]) for child in self.children}
        return [
            {
                **candidate,
                "version_id": candidate["document_id"],
                "logical_document_id": None,
                "version_number": None,
                "document_status": None,
                "is_active": None,
                "indexing_complete": None,
                "reason": (
                    "child_id_exists_in_postgres"
                    if candidate["vector_id"] in known_ids
                    else "no_postgres_child_document_or_pending_job"
                ),
                "verified": True,
                "eligible": candidate["vector_id"] not in known_ids,
            }
            for candidate in candidates
        ]

    def list_document_children(self, document_id: str) -> list[dict[str, Any]]:
        assert document_id == "doc-1"
        return self.children

    def get_document(self, document_id: str) -> dict[str, Any]:
        assert document_id == "doc-1"
        return self.document

    def list_document_parents(self, document_id: str) -> list[dict[str, Any]]:
        assert document_id == "doc-1"
        return self.parents


class _RepairIndex:
    def __init__(self, missing: list[str]) -> None:
        self.missing = set(missing)
        self.upserts: list[tuple[list[dict[str, Any]], list[list[float]]]] = []
        self.index_name = "fake-index"
        self.fetch_calls: list[list[str]] = []

    def missing_vector_ids(self, child_ids: list[str]) -> list[str]:
        return [child_id for child_id in child_ids if child_id in self.missing]

    def iter_vector_id_batches(self, **_: Any) -> Any:
        return iter(())

    def fetch_vector_records(self, _vector_ids: list[str]) -> list[dict[str, Any]]:
        self.fetch_calls.append(_vector_ids)
        return []

    def delete_vector_id(self, _: str) -> None:
        return None

    def upsert_vectors(
        self,
        children: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        self.upserts.append((children, embeddings))
        self.missing.difference_update(str(child["child_id"]) for child in children)


class _RepairEmbedder:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.inputs.extend(texts)
        return [[0.1, 0.2] for _ in texts]


class _RepairGraph:
    def __init__(self) -> None:
        self.identity_consistent = False
        self.counts = {
            "document_count": 0,
            "parent_count": 0,
            "child_count": 0,
            "entity_count": 0,
            "relation_count": 0,
        }
        self.rebuilt: tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]],
                            list[dict[str, Any]], list[dict[str, Any]]] | None = None

    def get_document_graph_counts(self, _: str) -> dict[str, int]:
        return self.counts

    def compare_document_graph_identity(
        self,
        document: dict[str, Any],
        parents: list[dict[str, Any]],
        children: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        relations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "document_id": document["document_id"],
            "consistent": self.identity_consistent,
            "nodes": {"entities": {"missing_ids": [] if self.identity_consistent else ["missing"]}},
            "relationships": {},
        }

    def replace_document_graph(
        self,
        document: dict[str, Any],
        parents: list[dict[str, Any]],
        children: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        relations: list[dict[str, Any]],
    ) -> None:
        self.rebuilt = (document, parents, children, entities, relations)
        self.identity_consistent = True
        self.counts = {
            "document_count": 1,
            "parent_count": len(parents),
            "child_count": len(children),
            "entity_count": len(
                {
                    " ".join(str(entity.get("name") or "").split()).casefold()
                    for entity in entities
                }
                | {
                    " ".join(str(name or "").split()).casefold()
                    for relation in relations
                    for name in (relation.get("source"), relation.get("target"))
                }
            ),
            "relation_count": len(relations),
        }


class _RepairGraphExtractor:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    def extract(self, text: str) -> dict[str, list[dict[str, Any]]]:
        self.inputs.append(text)
        return {
            "entities": [{"name": "Security"}],
            "relations": [{"source": "Security", "relation": "owns", "target": "policy"}],
        }


class _OrphanPostgres:
    def __init__(self) -> None:
        self.documents = {"staged-doc", "deleting-doc"}
        self.inflight_documents = {"processing-doc"}
        self.protect_on_enqueue = False
        self.jobs: dict[str, dict[str, Any]] = {}

    def list_documents_for_reconciliation(self) -> list[dict[str, Any]]:
        return []

    def classify_orphan_vector_candidates(
        self,
        candidates: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        results = []
        for candidate in candidates:
            doc_id = candidate["document_id"]
            if candidate["vector_id"] == "known-child":
                reason = "child_id_exists_in_postgres"
            elif doc_id in self.documents:
                reason = "document_version_exists_in_postgres"
            elif doc_id in self.inflight_documents:
                reason = "ingestion_job_pending_running_or_failed"
            else:
                reason = "no_postgres_child_document_or_pending_job"
            results.append(
                {
                    **candidate,
                    "version_id": doc_id,
                    "logical_document_id": None,
                    "version_number": None,
                    "document_status": None,
                    "is_active": None,
                    "indexing_complete": None,
                    "reason": reason,
                    "verified": True,
                    "eligible": reason
                    == "no_postgres_child_document_or_pending_job",
                }
            )
        return results

    def enqueue_orphan_vector_cleanup(
        self,
        index_name: str,
        candidate: dict[str, Any],
        requested_by: str,
    ) -> dict[str, Any]:
        job_id = f"job-{len(self.jobs) + 1}"
        job = {
            "job_id": job_id,
            "index_name": index_name,
            "vector_id": candidate["vector_id"],
            "document_id": candidate["document_id"],
            "version_id": candidate["version_id"],
            "classification_reason": candidate["reason"],
            "status": "pending",
            "attempt_count": 0,
            "requested_by": requested_by,
        }
        self.jobs[job_id] = job
        if self.protect_on_enqueue:
            self.documents.add(str(candidate["document_id"]))
        return job

    def claim_orphan_vector_cleanup_job(self, job_id: str) -> dict[str, Any] | None:
        job = self.jobs.get(job_id)
        if job is None or job["status"] not in {"pending", "failed"}:
            return None
        job["status"] = "running"
        job["attempt_count"] += 1
        return job

    def complete_orphan_vector_cleanup_job(
        self,
        job_id: str,
        status: str,
        last_error: str | None = None,
    ) -> dict[str, Any]:
        job = self.jobs[job_id]
        assert job["status"] == "running"
        job["status"] = status
        job["last_error"] = last_error
        return job


class _OrphanIndex:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.index_name = "fake-index"
        self.records = {str(record["vector_id"]): record for record in records}
        self.deleted: list[str] = []
        self.fail_delete_once = False

    def missing_vector_ids(self, _: list[str]) -> list[str]:
        return []

    def iter_vector_id_batches(self, prefix: str | None = None) -> Any:
        vector_ids = [
            vector_id
            for vector_id in self.records
            if prefix is None or vector_id.startswith(prefix)
        ]
        return iter([vector_ids] if vector_ids else [])

    def fetch_vector_records(self, vector_ids: list[str]) -> list[dict[str, Any]]:
        return [
            self.records[vector_id]
            for vector_id in vector_ids
            if vector_id in self.records
        ]

    def delete_vector_id(self, vector_id: str) -> None:
        if self.fail_delete_once:
            self.fail_delete_once = False
            raise RuntimeError("Pinecone delete failed.")
        self.deleted.append(vector_id)
        self.records.pop(vector_id, None)


def test_reconciliation_reports_missing_vectors_without_mutating_stores() -> None:
    reconciler = StoreReconciler(
        postgres_repository=_FakePostgres(),  # type: ignore[arg-type]
        primary_index=_FakeIndex(["child-2"]),  # type: ignore[arg-type]
        fallback_index=_FakeIndex([]),  # type: ignore[arg-type]
        graph_repository=_FakeGraph(),  # type: ignore[arg-type]
    )

    report = reconciler.run()

    assert report["documents_checked"] == 1
    assert report["consistent_documents"] == 0
    assert report["issue_count"] == 1
    assert report["issues"][0]["primary_missing_vector_count"] == 1
    assert report["issues"][0]["primary_missing_vector_sample"] == ["child-2"]
    assert (
        report["issues"][0]["expected_graph_counts"]
        == report["issues"][0]["actual_graph_counts"]
    )


def test_graph_identity_reconciliation_is_operator_scoped_and_read_only() -> None:
    class _IdentityGraph(_RepairGraph):
        def __init__(self) -> None:
            super().__init__()
            self.comparisons: list[tuple[Any, ...]] = []

        def compare_document_graph_identity(
            self,
            document: dict[str, Any],
            parents: list[dict[str, Any]],
            children: list[dict[str, Any]],
            entities: list[dict[str, Any]],
            relations: list[dict[str, Any]],
        ) -> dict[str, Any]:
            self.comparisons.append((document, parents, children, entities, relations))
            return {
                "document_id": document["document_id"],
                "consistent": False,
                "nodes": {"entities": {"missing_ids": ["entity-id"]}},
                "relationships": {},
            }

    postgres = _RepairPostgres()
    graph = _IdentityGraph()
    primary = _RepairIndex([])
    reconciler = StoreReconciler(
        postgres_repository=postgres,  # type: ignore[arg-type]
        primary_index=primary,  # type: ignore[arg-type]
        graph_repository=graph,  # type: ignore[arg-type]
        graph_extractor=_RepairGraphExtractor(),  # type: ignore[arg-type]
    )

    report = reconciler.reconcile_graph_identities("doc-1")

    assert report == {
        "documents_checked": 1,
        "consistent_documents": 0,
        "issue_count": 1,
        "issues": [
            {
                "document_id": "doc-1",
                "consistent": False,
                "nodes": {"entities": {"missing_ids": ["entity-id"]}},
                "relationships": {},
            }
        ],
    }
    assert len(graph.comparisons) == 1
    assert graph.comparisons[0][0] == postgres.document
    assert primary.fetch_calls == []
    assert primary.upserts == []
    assert graph.rebuilt is None


def test_orphan_scan_reports_only_postgres_verified_candidates() -> None:
    postgres = _OrphanPostgres()
    primary = _OrphanIndex(
        [
            {"vector_id": "orphan-1", "document_id": "gone-doc"},
            {"vector_id": "known-child", "document_id": "gone-doc"},
            {"vector_id": "staged-vector", "document_id": "staged-doc"},
            {"vector_id": "deleting-vector", "document_id": "deleting-doc"},
            {"vector_id": "processing-vector", "document_id": "processing-doc"},
            {"vector_id": "missing-metadata", "document_id": None},
        ]
    )
    reconciler = StoreReconciler(
        postgres_repository=postgres,  # type: ignore[arg-type]
        primary_index=primary,  # type: ignore[arg-type]
        fallback_index=_OrphanIndex([]),  # type: ignore[arg-type]
        graph_repository=_RepairGraph(),  # type: ignore[arg-type]
    )

    report = reconciler.scan_orphan_vectors("primary")
    index_report = report["indexes_scanned"][0]

    assert index_report["candidate_count"] == 1
    assert index_report["candidates"] == [
        {
            "index": "primary",
            "vector_id": "orphan-1",
            "document_id": "gone-doc",
            "version_id": "gone-doc",
            "logical_document_id": None,
            "version_number": None,
            "document_status": None,
            "is_active": None,
            "indexing_complete": None,
            "reason": "no_postgres_child_document_or_pending_job",
            "verified": True,
            "eligible": True,
        }
    ]
    assert index_report["protected_count"] == 4
    assert index_report["unverifiable_count"] == 1
    assert index_report["unverifiable_sample"][0]["vector_id"] == "missing-metadata"


def test_cleanup_rechecks_postgres_before_deleting_and_skips_changed_candidate() -> None:
    postgres = _OrphanPostgres()
    postgres.protect_on_enqueue = True
    index = _OrphanIndex([{"vector_id": "orphan-1", "document_id": "gone-doc"}])
    reconciler = StoreReconciler(
        postgres_repository=postgres,  # type: ignore[arg-type]
        primary_index=index,  # type: ignore[arg-type]
        fallback_index=_OrphanIndex([]),  # type: ignore[arg-type]
        graph_repository=_RepairGraph(),  # type: ignore[arg-type]
    )

    result = reconciler.delete_orphan_vector(
        "primary",
        "orphan-1",
        "operator",
        confirmed=True,
    )

    assert result["status"] == "skipped"
    assert result["last_error"] == "document_version_exists_in_postgres"
    assert index.deleted == []
    assert postgres.jobs["job-1"]["attempt_count"] == 1


def test_cleanup_service_rejects_missing_operator_confirmation() -> None:
    postgres = _OrphanPostgres()
    index = _OrphanIndex([{"vector_id": "orphan-1", "document_id": "gone-doc"}])
    reconciler = StoreReconciler(
        postgres_repository=postgres,  # type: ignore[arg-type]
        primary_index=index,  # type: ignore[arg-type]
        fallback_index=_OrphanIndex([]),  # type: ignore[arg-type]
        graph_repository=_RepairGraph(),  # type: ignore[arg-type]
    )

    try:
        reconciler.delete_orphan_vector(
            "primary",
            "orphan-1",
            "operator",
            confirmed=False,
        )
    except ValueError as exc:
        assert str(exc) == "Orphan-vector deletion requires explicit confirmation."
    else:
        raise AssertionError("Deletion without explicit confirmation must be rejected.")

    assert postgres.jobs == {}
    assert index.deleted == []


def test_cleanup_failure_is_audited_and_explicit_retry_succeeds() -> None:
    postgres = _OrphanPostgres()
    index = _OrphanIndex([{"vector_id": "orphan-1", "document_id": "gone-doc"}])
    index.fail_delete_once = True
    reconciler = StoreReconciler(
        postgres_repository=postgres,  # type: ignore[arg-type]
        primary_index=index,  # type: ignore[arg-type]
        fallback_index=_OrphanIndex([]),  # type: ignore[arg-type]
        graph_repository=_RepairGraph(),  # type: ignore[arg-type]
    )

    try:
        reconciler.delete_orphan_vector(
            "primary",
            "orphan-1",
            "operator",
            confirmed=True,
        )
    except RuntimeError as exc:
        assert str(exc) == "Pinecone delete failed."
    else:
        raise AssertionError("A failed Pinecone deletion must be surfaced.")

    failed_job = postgres.jobs["job-1"]
    assert failed_job["status"] == "failed"
    assert failed_job["attempt_count"] == 1
    assert failed_job["last_error"] == "Pinecone delete failed."

    retried = reconciler.process_orphan_vector_cleanup_job(
        "job-1",
        confirmed=True,
    )

    assert retried["status"] == "succeeded"
    assert retried["attempt_count"] == 2
    assert index.deleted == ["orphan-1"]


def test_orphan_delete_cli_is_dry_run_without_confirmation(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    class _DryRunReconciler:
        def __init__(self) -> None:
            self.deleted = False
            self.inspect_args: tuple[str, str] | None = None
            self.delete_args: tuple[str, str, str] | None = None

        def inspect_orphan_vector(self, index: str, vector_id: str) -> dict[str, Any]:
            self.inspect_args = (index, vector_id)
            return {
                "index": index,
                "vector_id": vector_id,
                "eligible": True,
                "reason": "verified",
            }

        def delete_orphan_vector(
            self,
            index: str,
            vector_id: str,
            requested_by: str,
        ) -> dict[str, Any]:
            self.deleted = True
            self.delete_args = (index, vector_id, requested_by)
            return {"deleted": True}

    reconciler = _DryRunReconciler()
    monkeypatch.setattr(document_admin, "StoreReconciler", lambda: reconciler)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "document_admin",
            "delete-orphan-vector",
            "--index",
            "primary",
            "--vector-id",
            "orphan-1",
        ],
    )

    document_admin.main()

    assert '"dry_run": true' in capsys.readouterr().out
    assert reconciler.deleted is False
    assert reconciler.inspect_args == ("primary", "orphan-1")
    assert reconciler.delete_args is None


def test_reconciliation_detects_orphan_vectors_in_both_indexes() -> None:
    reconciler = StoreReconciler(
        postgres_repository=_FakePostgres(),  # type: ignore[arg-type]
        primary_index=_FakeIndex([], [["child-1", "child-2", "orphan-primary"]]),  # type: ignore[arg-type]
        fallback_index=_FakeIndex([], [["child-1", "orphan-fallback"]]),  # type: ignore[arg-type]
        graph_repository=_FakeGraph(),  # type: ignore[arg-type]
    )

    report = reconciler.run()

    assert report["issue_count"] == 0
    assert report["consistent_documents"] == 1
    assert report["store_issue_count"] == 2
    assert report["orphan_vectors"]["checked"] is True
    assert report["orphan_vectors"]["primary"]["candidate_count"] == 1
    assert report["orphan_vectors"]["primary"]["candidates"][0]["vector_id"] == "orphan-primary"
    assert report["orphan_vectors"]["fallback"]["candidate_count"] == 1
    assert report["orphan_vectors"]["fallback"]["candidates"][0]["vector_id"] == "orphan-fallback"


def test_reconciliation_detects_missing_entities_and_relations_with_matching_structure() -> None:
    postgres = _RepairPostgres()
    graph = _RepairGraph()
    graph.counts = {
        "document_count": 1,
        "parent_count": 1,
        "child_count": 2,
        "entity_count": 0,
        "relation_count": 0,
    }
    reconciler = StoreReconciler(
        postgres_repository=postgres,  # type: ignore[arg-type]
        primary_index=_RepairIndex([]),  # type: ignore[arg-type]
        fallback_index=_RepairIndex([]),  # type: ignore[arg-type]
        graph_repository=graph,  # type: ignore[arg-type]
        graph_extractor=_RepairGraphExtractor(),  # type: ignore[arg-type]
    )

    report = reconciler.run(check_orphan_vectors=False)

    assert report["issue_count"] == 1
    assert report["issues"][0]["expected_graph_counts"]["entity_count"] == 2
    assert report["issues"][0]["expected_graph_counts"]["relation_count"] == 1
    assert report["issues"][0]["actual_graph_counts"]["entity_count"] == 0
    assert report["issues"][0]["actual_graph_counts"]["relation_count"] == 0


def test_repair_upserts_missing_vectors_and_rebuilds_full_graph() -> None:
    postgres = _RepairPostgres()
    primary = _RepairIndex(["child-2"])
    fallback = _RepairIndex(["child-1"])
    primary_embedder = _RepairEmbedder()
    fallback_embedder = _RepairEmbedder()
    graph = _RepairGraph()
    graph.counts = {
        "document_count": 1,
        "parent_count": 1,
        "child_count": 2,
        "entity_count": 2,
        "relation_count": 1,
    }
    graph_extractor = _RepairGraphExtractor()
    reconciler = StoreReconciler(
        postgres_repository=postgres,  # type: ignore[arg-type]
        primary_index=primary,  # type: ignore[arg-type]
        fallback_index=fallback,  # type: ignore[arg-type]
        graph_repository=graph,  # type: ignore[arg-type]
        primary_embedder=primary_embedder,  # type: ignore[arg-type]
        fallback_embedder=fallback_embedder,  # type: ignore[arg-type]
        graph_extractor=graph_extractor,  # type: ignore[arg-type]
    )

    preview = reconciler.repair("doc-1")

    assert preview["dry_run"] is True
    assert preview["plan"]["primary_missing_vector_count"] == 1
    assert preview["plan"]["fallback_missing_vector_count"] == 1
    assert preview["plan"]["graph_rebuild_required"] is True
    assert preview["report"]["issue_count"] == 1
    assert (
        preview["report"]["issues"][0]["expected_graph_counts"]
        == preview["report"]["issues"][0]["actual_graph_counts"]
    )
    assert primary.upserts == []
    assert fallback.upserts == []
    assert graph.rebuilt is None

    result = reconciler.repair("doc-1", confirmed=True)

    assert result["dry_run"] is False
    assert result["repaired"] == {
        "primary_vector_count": 1,
        "fallback_vector_count": 1,
        "graph_rebuilt": True,
    }
    assert result["plan"]["graph_rebuild_required"] is True
    assert result["graph_identity_report"]["consistent"] is True
    assert result["report"]["issue_count"] == 0
    assert result["report"]["orphan_vectors"]["checked"] is False
    assert primary_embedder.inputs == ["Child text 2"]
    assert fallback_embedder.inputs == ["Child text 1"]
    assert primary.upserts[0][0][0]["child_id"] == "child-2"
    assert fallback.upserts[0][0][0]["child_id"] == "child-1"
    assert graph_extractor.inputs == [postgres.document["content"]] * 4
    assert graph.rebuilt is not None
    assert graph.rebuilt[1] == postgres.parents
    assert graph.rebuilt[2] == postgres.children
    assert graph.rebuilt[3] == [{"name": "Security"}]
    assert graph.rebuilt[4][0]["relation"] == "owns"


def test_repair_is_noop_for_consistent_document() -> None:
    postgres = _RepairPostgres()
    primary = _RepairIndex([])
    fallback = _RepairIndex([])
    graph = _RepairGraph()
    graph.identity_consistent = True
    graph.counts = {
        "document_count": 1,
        "parent_count": 1,
        "child_count": 2,
        "entity_count": 1,
        "relation_count": 0,
    }
    primary_embedder = _RepairEmbedder()
    fallback_embedder = _RepairEmbedder()
    reconciler = StoreReconciler(
        postgres_repository=postgres,  # type: ignore[arg-type]
        primary_index=primary,  # type: ignore[arg-type]
        fallback_index=fallback,  # type: ignore[arg-type]
        graph_repository=graph,  # type: ignore[arg-type]
        primary_embedder=primary_embedder,  # type: ignore[arg-type]
        fallback_embedder=fallback_embedder,  # type: ignore[arg-type]
    )

    result = reconciler.repair("doc-1")

    assert result["dry_run"] is True
    assert result["plan"]["graph_rebuild_required"] is False
    assert result["repaired"] == {
        "primary_vector_count": 0,
        "fallback_vector_count": 0,
        "graph_rebuilt": False,
    }
    assert result["report"]["issue_count"] == 0
    assert primary_embedder.inputs == []
    assert fallback_embedder.inputs == []
    assert graph.rebuilt is None


def test_repair_cli_previews_unless_explicitly_confirmed(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    class _RepairCommand:
        def __init__(self) -> None:
            self.confirmations: list[bool] = []

        def repair(self, document_id: str, *, confirmed: bool) -> dict[str, Any]:
            assert document_id == "doc-1"
            self.confirmations.append(confirmed)
            return {"dry_run": not confirmed}

    command = _RepairCommand()
    monkeypatch.setattr(document_admin, "StoreReconciler", lambda: command)
    monkeypatch.setattr(
        sys,
        "argv",
        ["document_admin", "repair", "--document-id", "doc-1"],
    )

    document_admin.main()

    assert '"dry_run": true' in capsys.readouterr().out
    assert command.confirmations == [False]

    monkeypatch.setattr(
        sys,
        "argv",
        ["document_admin", "repair", "--document-id", "doc-1", "--confirm"],
    )
    document_admin.main()

    assert '"dry_run": false' in capsys.readouterr().out
    assert command.confirmations == [False, True]


def test_repair_rejects_non_active_document() -> None:
    reconciler = StoreReconciler(
        postgres_repository=_FakePostgres(),  # type: ignore[arg-type]
        primary_index=_FakeIndex([]),  # type: ignore[arg-type]
        fallback_index=_FakeIndex([]),  # type: ignore[arg-type]
        graph_repository=_FakeGraph(),  # type: ignore[arg-type]
    )

    try:
        reconciler.repair("inactive-doc")
    except ValueError as exc:
        assert "Active completed document" in str(exc)
    else:
        raise AssertionError("Repair must not operate on inactive documents.")
