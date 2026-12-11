from __future__ import annotations

import argparse
import json
from typing import Any

from app.core.config import settings
from app.db.pinecone_child_index import PineconeChildIndex
from app.db.repositories.graph_repository import GraphRepository
from app.db.repositories.postgres_repository import PostgresRepository


class TenantDataMigrator:
    def __init__(
        self,
        postgres: PostgresRepository | None = None,
        primary_index: PineconeChildIndex | None = None,
        fallback_index: PineconeChildIndex | None = None,
        graph_repository: GraphRepository | None = None,
    ) -> None:
        self.postgres = postgres or PostgresRepository()
        self.primary_index = primary_index
        self.fallback_index = fallback_index
        self.graph_repository = graph_repository

    @staticmethod
    def _validate_tenants(source_tenant: str, target_tenant: str) -> None:
        if source_tenant != "default":
            raise ValueError("Only the legacy 'default' tenant can be migrated.")
        if (
            not target_tenant.startswith("org_")
            or len(target_tenant) <= len("org_")
            or target_tenant.strip() != target_tenant
        ):
            raise ValueError("The target tenant must be a valid Auth0 Organization ID.")

    def _snapshot(self, target_tenant: str) -> dict[str, Any]:
        self._validate_tenants("default", target_tenant)
        return self.postgres.tenant_migration_snapshot("default", target_tenant)

    @staticmethod
    def _plan(snapshot: dict[str, Any]) -> dict[str, Any]:
        return {
            "dry_run": True,
            "source_tenant": "default",
            "target_tenant": snapshot["target_tenant"],
            "document_count": snapshot["document_count"],
            "parent_count": snapshot["parent_count"],
            "child_vector_count": len(snapshot["child_documents"]),
            "ingestion_job_count": snapshot["job_count"],
            "pending_ingestion_job_count": snapshot["pending_job_count"],
            "running_ingestion_job_count": snapshot["running_job_count"],
            "shadow_review_event_count": snapshot["shadow_review_event_count"],
            "target_document_count": snapshot["target_document_count"],
            "can_apply": (
                snapshot["target_document_count"] == 0
                and snapshot["running_job_count"] == 0
            ),
        }

    def preview(self, target_tenant: str) -> dict[str, Any]:
        return self._plan(self._snapshot(target_tenant))

    def migrate(self, target_tenant: str, confirmed: bool = False) -> dict[str, Any]:
        snapshot = self._snapshot(target_tenant)
        plan = self._plan(snapshot)
        if not confirmed:
            return plan
        if snapshot["target_document_count"]:
            raise RuntimeError(
                f"Tenant '{target_tenant}' already has documents; "
                "refusing to merge tenant data."
            )
        if snapshot["running_job_count"]:
            raise RuntimeError(
                "Ingestion jobs are still running for the source tenant. "
                "Stop the workers and retry the migration."
            )

        child_documents = snapshot["child_documents"]
        if child_documents:
            indexes = (self._primary_index(), self._fallback_index())
            vector_ids_by_index = [
                self._validate_index_tenant_metadata(
                    index,
                    child_documents,
                    "default",
                    target_tenant,
                )
                for index in indexes
            ]
            for index, vector_ids in zip(indexes, vector_ids_by_index):
                index.update_vector_tenant(vector_ids, target_tenant)

        document_ids = snapshot["document_ids"]
        if document_ids:
            self._graph().update_document_tenant(
                document_ids,
                source_tenant="default",
                target_tenant=target_tenant,
            )

        changed_rows = self.postgres.migrate_tenant_data(
            source_tenant="default",
            target_tenant=target_tenant,
            expected_document_ids=set(document_ids),
        )
        return {
            **plan,
            "dry_run": False,
            "can_apply": True,
            "updated_rows": changed_rows,
        }

    @staticmethod
    def _validate_index_tenant_metadata(
        index: PineconeChildIndex,
        child_documents: dict[str, str],
        source_tenant: str,
        target_tenant: str,
    ) -> list[str]:
        expected_ids = set(child_documents)
        records = index.fetch_vector_records(sorted(expected_ids))
        records_by_id = {record["vector_id"]: record for record in records}
        if set(records_by_id) != expected_ids:
            missing = sorted(expected_ids - set(records_by_id))
            raise RuntimeError(
                f"Pinecone index '{index.index_name}' is missing "
                f"{len(missing)} expected child vectors; migration stopped."
            )

        vectors_to_update: list[str] = []
        for vector_id, document_id in child_documents.items():
            record = records_by_id[vector_id]
            metadata = record["metadata"]
            if record["document_id"] != document_id:
                raise RuntimeError(
                    f"Pinecone vector '{vector_id}' has unexpected document metadata; "
                    "migration stopped."
                )
            current_tenant = metadata.get("tenant_id")
            if current_tenant == source_tenant:
                vectors_to_update.append(vector_id)
            elif current_tenant != target_tenant:
                raise RuntimeError(
                    f"Pinecone vector '{vector_id}' has unexpected tenant metadata; "
                    "migration stopped."
                )
        return vectors_to_update

    def _primary_index(self) -> PineconeChildIndex:
        if self.primary_index is None:
            self.primary_index = PineconeChildIndex()
        return self.primary_index

    def _fallback_index(self) -> PineconeChildIndex:
        if self.fallback_index is None:
            if not settings.pinecone_fallback_index_name:
                raise RuntimeError(
                    "PINECONE_FALLBACK_INDEX_NAME is required for tenant migration."
                )
            self.fallback_index = PineconeChildIndex(
                index_name=settings.pinecone_fallback_index_name,
                dimension=settings.pinecone_fallback_dimension,
            )
        return self.fallback_index

    def _graph(self) -> GraphRepository:
        if self.graph_repository is None:
            self.graph_repository = GraphRepository()
        return self.graph_repository


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Move legacy default-tenant data into one Auth0 Organization."
    )
    parser.add_argument("--target-tenant", required=True, help="Auth0 org_... ID.")
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Update tenant metadata in PostgreSQL, Pinecone, and FalkorDB.",
    )
    args = parser.parse_args()
    report = TenantDataMigrator().migrate(
        target_tenant=args.target_tenant,
        confirmed=args.confirm,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
