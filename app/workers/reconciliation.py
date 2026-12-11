from __future__ import annotations

from typing import Any

from app.core.config import settings
from app.db.pinecone_child_index import PineconeChildIndex
from app.db.repositories.graph_repository import GraphRepository
from app.db.repositories.postgres_repository import PostgresRepository
from app.ingestion.embeddings.embedder import Embedder
from app.ingestion.graph_extraction.extractor import GraphExtractor


class StoreReconciler:
    def __init__(
        self,
        postgres_repository: PostgresRepository | None = None,
        primary_index: PineconeChildIndex | None = None,
        fallback_index: PineconeChildIndex | None = None,
        graph_repository: GraphRepository | None = None,
        primary_embedder: Embedder | None = None,
        fallback_embedder: Embedder | None = None,
        graph_extractor: GraphExtractor | None = None,
    ) -> None:
        self._postgres = postgres_repository or PostgresRepository()
        self._primary = primary_index or PineconeChildIndex()
        self._fallback = fallback_index
        if self._fallback is None and settings.pinecone_fallback_index_name:
            self._fallback = PineconeChildIndex(
                index_name=settings.pinecone_fallback_index_name,
                dimension=settings.pinecone_fallback_dimension,
            )
        self._graph = graph_repository or GraphRepository()
        self._primary_embedder = primary_embedder
        self._fallback_embedder = fallback_embedder
        self._graph_extractor = graph_extractor or GraphExtractor(
            enabled=settings.graph_extraction_enabled
        )

    def run(
        self,
        document_id: str | None = None,
        check_orphan_vectors: bool = True,
    ) -> dict[str, Any]:
        documents = self._postgres.list_documents_for_reconciliation()
        if document_id is not None:
            documents = [
                document
                for document in documents
                if str(document["document_id"]) == document_id
            ]
        child_owners = {
            str(child_id): str(document["document_id"])
            for document in documents
            for child_id in document["child_ids"]
        }
        expected_child_ids = list(child_owners)
        primary_missing = self._primary.missing_vector_ids(expected_child_ids)
        fallback_missing = (
            self._fallback.missing_vector_ids(expected_child_ids)
            if self._fallback is not None
            else None
        )
        primary_missing_by_document = self._group_missing(primary_missing, child_owners)
        fallback_missing_by_document = (
            self._group_missing(fallback_missing, child_owners)
            if fallback_missing is not None
            else {}
        )
        issues: list[dict[str, Any]] = []
        for document in documents:
            document_id = str(document["document_id"])
            child_ids = [str(child_id) for child_id in document["child_ids"]]
            primary_document_missing = primary_missing_by_document.get(document_id, [])
            fallback_document_missing = fallback_missing_by_document.get(document_id, [])
            graph_counts = self._graph.get_document_graph_counts(document_id)
            content = self._postgres.get_document_content(document_id)
            if content is None:
                raise RuntimeError(
                    f"Active document '{document_id}' changed during reconciliation."
                )
            graph_payload = self._graph_extractor.extract(content)
            expected_graph_counts = {
                "document_count": 1,
                "parent_count": int(document["parent_count"]),
                "child_count": int(document["child_count"]),
                "entity_count": self._expected_entity_count(graph_payload),
                "relation_count": len(graph_payload["relations"]),
            }
            if (
                primary_document_missing
                or fallback_document_missing
                or graph_counts != expected_graph_counts
            ):
                issues.append(
                    {
                        "document_id": document_id,
                        "title": document["title"],
                        "child_count": len(child_ids),
                        "primary_missing_vector_count": len(primary_document_missing),
                        "primary_missing_vector_sample": primary_document_missing[:20],
                        "fallback_missing_vector_count": (
                            len(fallback_document_missing)
                            if self._fallback is not None
                            else None
                        ),
                        "fallback_missing_vector_sample": (
                            fallback_document_missing[:20]
                            if self._fallback is not None
                            else None
                        ),
                        "expected_graph_counts": expected_graph_counts,
                        "actual_graph_counts": graph_counts,
                    }
                )
        primary_orphans = (
            self._find_orphan_vectors("primary", self._primary)
            if check_orphan_vectors
            else None
        )
        fallback_orphans = (
            self._find_orphan_vectors("fallback", self._fallback)
            if check_orphan_vectors and self._fallback is not None
            else None
        )
        orphan_index_issue_count = sum(
            summary is not None and summary["candidate_count"] > 0
            for summary in (primary_orphans, fallback_orphans)
        )
        return {
            "documents_checked": len(documents),
            "consistent_documents": len(documents) - len(issues),
            "issue_count": len(issues),
            "store_issue_count": len(issues) + orphan_index_issue_count,
            "fallback_index_checked": self._fallback is not None,
            "orphan_vectors": {
                "checked": check_orphan_vectors,
                "primary": primary_orphans,
                "fallback": fallback_orphans,
            },
            "issues": issues,
        }

    def reconcile_graph_identities(
        self,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        documents = self._postgres.list_documents_for_reconciliation()
        if document_id is not None:
            documents = [
                document
                for document in documents
                if str(document["document_id"]) == document_id
            ]
            if not documents:
                raise ValueError(
                    f"Active completed document '{document_id}' was not found "
                    "for graph identity reconciliation."
                )

        reports = []
        for document_summary in documents:
            current_id = str(document_summary["document_id"])
            document = self._postgres.get_document(current_id)
            parents = self._postgres.list_document_parents(current_id)
            children = self._postgres.list_document_children(current_id)
            if document is None:
                raise RuntimeError(
                    f"Active document '{current_id}' changed during graph identity reconciliation."
                )
            if (
                len(parents) != int(document_summary["parent_count"])
                or len(children) != int(document_summary["child_count"])
            ):
                raise RuntimeError(
                    f"PostgreSQL chunk data for active document '{current_id}' "
                    "changed during graph identity reconciliation."
                )
            graph_payload = self._graph_extractor.extract(str(document["content"]))
            reports.append(
                self._graph.compare_document_graph_identity(
                    document,
                    parents,
                    children,
                    graph_payload["entities"],
                    graph_payload["relations"],
                )
            )

        issue_count = sum(not report["consistent"] for report in reports)
        return {
            "documents_checked": len(reports),
            "consistent_documents": len(reports) - issue_count,
            "issue_count": issue_count,
            "issues": [report for report in reports if not report["consistent"]],
        }

    def scan_orphan_vectors(
        self,
        index_name: str = "all",
        prefix: str | None = None,
    ) -> dict[str, Any]:
        if index_name == "primary":
            indexes = [("primary", self._primary)]
        elif index_name == "fallback":
            if self._fallback is None:
                raise ValueError("No fallback Pinecone index is configured.")
            indexes = [("fallback", self._fallback)]
        elif index_name == "all":
            indexes = [("primary", self._primary)]
            if self._fallback is not None:
                indexes.append(("fallback", self._fallback))
        else:
            raise ValueError("Index must be 'primary', 'fallback', or 'all'.")
        return {
            "indexes_scanned": [
                self._find_orphan_vectors(role, index, prefix)
                for role, index in indexes
            ]
        }

    def inspect_orphan_vector(self, index_name: str, vector_id: str) -> dict[str, Any]:
        index = self._get_index(index_name)
        records = index.fetch_vector_records([vector_id])
        if not records:
            return {
                "index": index_name,
                "vector_id": vector_id,
                "document_id": None,
                "version_id": None,
                "reason": "vector_not_found",
                "verified": False,
                "eligible": False,
            }
        record = records[0]
        if record["document_id"] is None:
            return {
                "index": index_name,
                "vector_id": vector_id,
                "document_id": None,
                "version_id": None,
                "reason": "missing_document_id_metadata",
                "verified": False,
                "eligible": False,
            }
        classifications = self._postgres.classify_orphan_vector_candidates(
            [
                {
                    "vector_id": vector_id,
                    "document_id": str(record["document_id"]),
                }
            ]
        )
        if len(classifications) != 1:
            raise RuntimeError(
                f"PostgreSQL did not classify vector '{vector_id}' exactly once."
            )
        return {"index": index_name, **classifications[0]}

    def delete_orphan_vector(
        self,
        index_name: str,
        vector_id: str,
        requested_by: str,
        *,
        confirmed: bool,
    ) -> dict[str, Any]:
        if not confirmed:
            raise ValueError("Orphan-vector deletion requires explicit confirmation.")
        classification = self.inspect_orphan_vector(index_name, vector_id)
        if not classification["eligible"]:
            return {
                "deleted": False,
                "classification": classification,
                "reason": "vector_is_not_a_verified_orphan",
            }
        job = self._postgres.enqueue_orphan_vector_cleanup(
            index_name,
            classification,
            requested_by,
        )
        if job["status"] == "running":
            return {
                "deleted": False,
                "job": job,
                "reason": "cleanup_job_already_running",
            }
        return self.process_orphan_vector_cleanup_job(
            str(job["job_id"]),
            confirmed=True,
        )

    def process_orphan_vector_cleanup_job(
        self,
        job_id: str,
        *,
        confirmed: bool,
    ) -> dict[str, Any]:
        if not confirmed:
            raise ValueError("Orphan-vector cleanup requires explicit confirmation.")
        job = self._postgres.claim_orphan_vector_cleanup_job(job_id)
        if job is None:
            raise ValueError(
                f"Orphan-vector cleanup job '{job_id}' was not found or is not retryable."
            )
        try:
            index_name = self._index_role(str(job["index_name"]))
            classification = self.inspect_orphan_vector(
                index_name,
                str(job["vector_id"]),
            )
            if (
                not classification["eligible"]
                or classification["document_id"] != job["document_id"]
            ):
                return self._postgres.complete_orphan_vector_cleanup_job(
                    job_id,
                    "skipped",
                    str(classification["reason"]),
                )
            self._get_index(index_name).delete_vector_id(str(job["vector_id"]))
        except Exception as exc:
            self._postgres.complete_orphan_vector_cleanup_job(
                job_id,
                "failed",
                str(exc)[:2000],
            )
            raise
        return self._postgres.complete_orphan_vector_cleanup_job(
            job_id,
            "succeeded",
        )

    def repair(
        self,
        document_id: str,
        *,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        documents = self._postgres.list_documents_for_reconciliation()
        document_summary = next(
            (
                item
                for item in documents
                if str(item["document_id"]) == document_id
            ),
            None,
        )
        if document_summary is None:
            raise ValueError(
                f"Active completed document '{document_id}' was not found for reconciliation."
            )

        document = self._postgres.get_document(document_id)
        parents = self._postgres.list_document_parents(document_id)
        children = self._postgres.list_document_children(document_id)
        if document is None:
            raise RuntimeError(
                f"Active document '{document_id}' disappeared during graph repair."
            )
        if (
            len(parents) != int(document_summary["parent_count"])
            or len(children) != int(document_summary["child_count"])
        ):
            raise RuntimeError(
                f"PostgreSQL chunk data for active document '{document_id}' changed "
                "during repair planning."
            )

        children_by_id = {str(child["child_id"]): child for child in children}
        expected_child_ids = list(children_by_id)
        primary_missing = self._primary.missing_vector_ids(expected_child_ids)
        fallback_missing = (
            self._fallback.missing_vector_ids(expected_child_ids)
            if self._fallback is not None
            else []
        )
        graph_payload = self._graph_extractor.extract(str(document["content"]))
        graph_identity = self._graph.compare_document_graph_identity(
            document,
            parents,
            children,
            graph_payload["entities"],
            graph_payload["relations"],
        )
        plan = {
            "primary_missing_vector_count": len(primary_missing),
            "primary_missing_vector_sample": primary_missing[:20],
            "fallback_missing_vector_count": len(fallback_missing),
            "fallback_missing_vector_sample": fallback_missing[:20],
            "graph_rebuild_required": not graph_identity["consistent"],
            "graph_differences": graph_identity,
        }
        repaired = {
            "primary_vector_count": 0,
            "fallback_vector_count": 0,
            "graph_rebuilt": False,
        }
        if not confirmed:
            return {
                "document_id": document_id,
                "dry_run": True,
                "plan": plan,
                "repaired": repaired,
                "report": self.run(
                    document_id=document_id,
                    check_orphan_vectors=False,
                ),
            }

        if primary_missing:
            self._upsert_missing_vectors(
                self._primary,
                self._primary_embedder_client(),
                primary_missing,
                children_by_id,
            )
            repaired["primary_vector_count"] = len(primary_missing)

        if self._fallback is not None and fallback_missing:
            self._upsert_missing_vectors(
                self._fallback,
                self._fallback_embedder_client(),
                fallback_missing,
                children_by_id,
            )
            repaired["fallback_vector_count"] = len(fallback_missing)

        if plan["graph_rebuild_required"]:
            self._graph.replace_document_graph(
                document,
                parents,
                children,
                graph_payload["entities"],
                graph_payload["relations"],
            )
            repaired["graph_rebuilt"] = True

        final_report = self.run(
            document_id=document_id,
            check_orphan_vectors=False,
        )
        final_identity = self._graph.compare_document_graph_identity(
            document,
            parents,
            children,
            graph_payload["entities"],
            graph_payload["relations"],
        )
        if final_report["issue_count"] or not final_identity["consistent"]:
            raise RuntimeError(
                f"Repair did not restore consistency for active document "
                f"'{document_id}'."
            )
        return {
            "document_id": document_id,
            "dry_run": False,
            "plan": plan,
            "repaired": repaired,
            "report": final_report,
            "graph_identity_report": final_identity,
        }

    @staticmethod
    def _expected_entity_count(graph_payload: dict[str, list[dict[str, Any]]]) -> int:
        names = {
            " ".join(str(entity.get("name") or "").split()).casefold()
            for entity in graph_payload["entities"]
        }
        for relation in graph_payload["relations"]:
            names.add(" ".join(str(relation.get("source") or "").split()).casefold())
            names.add(" ".join(str(relation.get("target") or "").split()).casefold())
        return len(names)

    def _find_orphan_vectors(
        self,
        index_role: str,
        index: PineconeChildIndex,
        prefix: str | None = None,
    ) -> dict[str, Any]:
        candidate_records: list[dict[str, Any]] = []
        protected_count = 0
        protected_sample: list[dict[str, Any]] = []
        unverifiable_count = 0
        unverifiable_sample: list[dict[str, Any]] = []
        vectors_scanned = 0
        vectors_disappeared = 0
        for vector_ids in index.iter_vector_id_batches(prefix=prefix):
            records = index.fetch_vector_records(vector_ids)
            vectors_scanned += len(records)
            vectors_disappeared += len(vector_ids) - len(records)
            candidates = [
                {
                    "vector_id": str(record["vector_id"]),
                    "document_id": str(record["document_id"]),
                }
                for record in records
                if record["document_id"] is not None
            ]
            classifications = self._postgres.classify_orphan_vector_candidates(
                candidates
            )
            if len(classifications) != len(candidates):
                raise RuntimeError(
                    f"PostgreSQL classified {len(classifications)} of "
                    f"{len(candidates)} vectors from the {index_role} index."
                )
            for classification in classifications:
                record = {"index": index_role, **classification}
                if classification["eligible"]:
                    candidate_records.append(record)
                else:
                    protected_count += 1
                    if len(protected_sample) < 20:
                        protected_sample.append(record)
            for record in records:
                if record["document_id"] is not None:
                    continue
                unverifiable_count += 1
                if len(unverifiable_sample) < 20:
                    unverifiable_sample.append(
                        {
                            "index": index_role,
                            "vector_id": record["vector_id"],
                            "document_id": None,
                            "version_id": None,
                            "reason": "missing_document_id_metadata",
                            "verified": False,
                            "eligible": False,
                        }
                    )
        return {
            "index": index_role,
            "pinecone_index_name": index.index_name,
            "vectors_scanned": vectors_scanned,
            "vectors_disappeared_during_scan": vectors_disappeared,
            "candidate_count": len(candidate_records),
            "candidates": candidate_records,
            "protected_count": protected_count,
            "protected_sample": protected_sample,
            "unverifiable_count": unverifiable_count,
            "unverifiable_sample": unverifiable_sample,
        }

    def _get_index(self, index_role: str) -> PineconeChildIndex:
        if index_role == "primary":
            return self._primary
        if index_role == "fallback" and self._fallback is not None:
            return self._fallback
        raise ValueError(f"Pinecone index role '{index_role}' is not configured.")

    def _index_role(self, index_name: str) -> str:
        if index_name in {"primary", self._primary.index_name}:
            return "primary"
        if self._fallback is not None and index_name in {
            "fallback",
            self._fallback.index_name,
        }:
            return "fallback"
        raise RuntimeError(
            f"Cleanup job refers to unconfigured Pinecone index '{index_name}'."
        )

    @staticmethod
    def _upsert_missing_vectors(
        index: PineconeChildIndex,
        embedder: Embedder,
        missing_ids: list[str],
        children_by_id: dict[str, dict[str, Any]],
    ) -> None:
        missing_children = [children_by_id[child_id] for child_id in missing_ids]
        embeddings = embedder.embed_texts(
            [str(child["text"]) for child in missing_children]
        )
        index.upsert_vectors(missing_children, embeddings)

    def _primary_embedder_client(self) -> Embedder:
        if self._primary_embedder is None:
            self._primary_embedder = Embedder(
                model_name=settings.nvidia_embed_model,
                embedding_dim=settings.embed_dim,
            )
        return self._primary_embedder

    def _fallback_embedder_client(self) -> Embedder:
        if self._fallback_embedder is None:
            self._fallback_embedder = Embedder(
                model_name=settings.nvidia_embed_model,
                embedding_dim=settings.pinecone_fallback_dimension,
            )
        return self._fallback_embedder

    @staticmethod
    def _group_missing(
        missing_ids: list[str],
        child_owners: dict[str, str],
    ) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for child_id in missing_ids:
            document_id = child_owners[child_id]
            grouped.setdefault(document_id, []).append(child_id)
        return grouped
