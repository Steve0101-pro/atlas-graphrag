from __future__ import annotations

from typing import Any

import pytest

from app.workers.tenant_migration import TenantDataMigrator


_CHILD_ID = "doc-1:child:0"
_DOCUMENT_ID = "doc-1"
_TARGET_TENANT = "org_1T1msHlE1D4oh3XO"


class _FakePostgres:
    def __init__(self) -> None:
        self.snapshot = {
            "source_tenant": "default",
            "target_tenant": _TARGET_TENANT,
            "target_document_count": 0,
            "document_count": 1,
            "parent_count": 1,
            "document_ids": [_DOCUMENT_ID],
            "child_documents": {_CHILD_ID: _DOCUMENT_ID},
            "job_count": 2,
            "running_job_count": 0,
            "pending_job_count": 1,
            "shadow_review_event_count": 3,
        }
        self.migration_args: dict[str, Any] | None = None

    def tenant_migration_snapshot(
        self,
        source_tenant: str,
        target_tenant: str,
    ) -> dict[str, Any]:
        assert source_tenant == "default"
        assert target_tenant == _TARGET_TENANT
        return self.snapshot

    def migrate_tenant_data(self, **kwargs: Any) -> dict[str, int]:
        self.migration_args = kwargs
        return {
            "documents": 1,
            "parents": 1,
            "children": 1,
            "ingestion_jobs": 2,
            "shadow_review_events": 3,
        }


class _FakeIndex:
    def __init__(self, index_name: str, tenant_id: str = "default") -> None:
        self.index_name = index_name
        self.records = {
            _CHILD_ID: {
                "vector_id": _CHILD_ID,
                "document_id": _DOCUMENT_ID,
                "metadata": {"document_id": _DOCUMENT_ID, "tenant_id": tenant_id},
            }
        }
        self.updated_ids: list[str] = []

    def fetch_vector_records(self, vector_ids: list[str]) -> list[dict[str, Any]]:
        return [self.records[vector_id] for vector_id in vector_ids if vector_id in self.records]

    def update_vector_tenant(self, vector_ids: list[str], tenant_id: str) -> None:
        for vector_id in vector_ids:
            self.records[vector_id]["metadata"]["tenant_id"] = tenant_id
            self.updated_ids.append(vector_id)


class _FakeGraph:
    def __init__(self) -> None:
        self.updates: list[tuple[list[str], str, str]] = []

    def update_document_tenant(
        self,
        document_ids: list[str],
        source_tenant: str,
        target_tenant: str,
    ) -> None:
        self.updates.append((document_ids, source_tenant, target_tenant))


def _migrator(
    postgres: _FakePostgres | None = None,
    primary: _FakeIndex | None = None,
    fallback: _FakeIndex | None = None,
    graph: _FakeGraph | None = None,
) -> TenantDataMigrator:
    return TenantDataMigrator(
        postgres=postgres or _FakePostgres(),  # type: ignore[arg-type]
        primary_index=primary or _FakeIndex("primary"),  # type: ignore[arg-type]
        fallback_index=fallback or _FakeIndex("fallback"),  # type: ignore[arg-type]
        graph_repository=graph or _FakeGraph(),  # type: ignore[arg-type]
    )


def test_preview_is_read_only_and_reports_migration_scope() -> None:
    postgres = _FakePostgres()
    migrator = _migrator(postgres=postgres)

    report = migrator.migrate(_TARGET_TENANT)

    assert report == {
        "dry_run": True,
        "source_tenant": "default",
        "target_tenant": _TARGET_TENANT,
        "document_count": 1,
        "parent_count": 1,
        "child_vector_count": 1,
        "ingestion_job_count": 2,
        "pending_ingestion_job_count": 1,
        "running_ingestion_job_count": 0,
        "shadow_review_event_count": 3,
        "target_document_count": 0,
        "can_apply": True,
    }
    assert postgres.migration_args is None


def test_confirmed_migration_updates_both_indexes_graph_and_postgres() -> None:
    postgres = _FakePostgres()
    primary = _FakeIndex("primary")
    fallback = _FakeIndex("fallback")
    graph = _FakeGraph()
    migrator = _migrator(postgres, primary, fallback, graph)

    report = migrator.migrate(_TARGET_TENANT, confirmed=True)

    assert primary.updated_ids == [_CHILD_ID]
    assert fallback.updated_ids == [_CHILD_ID]
    assert graph.updates == [([_DOCUMENT_ID], "default", _TARGET_TENANT)]
    assert postgres.migration_args == {
        "source_tenant": "default",
        "target_tenant": _TARGET_TENANT,
        "expected_document_ids": {_DOCUMENT_ID},
    }
    assert report["dry_run"] is False
    assert report["updated_rows"]["documents"] == 1


def test_migration_stops_before_writes_when_an_index_vector_is_missing() -> None:
    postgres = _FakePostgres()
    primary = _FakeIndex("primary")
    fallback = _FakeIndex("fallback")
    fallback.records.clear()
    graph = _FakeGraph()
    migrator = _migrator(postgres, primary, fallback, graph)

    with pytest.raises(RuntimeError, match="missing 1 expected child vectors"):
        migrator.migrate(_TARGET_TENANT, confirmed=True)

    assert primary.updated_ids == []
    assert graph.updates == []
    assert postgres.migration_args is None


@pytest.mark.parametrize(
    ("target_document_count", "running_job_count", "error"),
    [
        (1, 0, "already has documents"),
        (0, 1, "still running"),
    ],
)
def test_migration_refuses_nonempty_target_or_running_ingestion_jobs(
    target_document_count: int,
    running_job_count: int,
    error: str,
) -> None:
    postgres = _FakePostgres()
    postgres.snapshot["target_document_count"] = target_document_count
    postgres.snapshot["running_job_count"] = running_job_count
    primary = _FakeIndex("primary")
    fallback = _FakeIndex("fallback")
    graph = _FakeGraph()

    with pytest.raises(RuntimeError, match=error):
        _migrator(postgres, primary, fallback, graph).migrate(
            _TARGET_TENANT,
            confirmed=True,
        )

    assert primary.updated_ids == []
    assert fallback.updated_ids == []
    assert graph.updates == []
    assert postgres.migration_args is None


def test_migration_rejects_non_auth0_target_id() -> None:
    with pytest.raises(ValueError, match="Auth0 Organization ID"):
        _migrator().migrate("default", confirmed=True)
