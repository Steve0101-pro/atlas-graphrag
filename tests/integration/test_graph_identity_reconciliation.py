from __future__ import annotations

import os
import uuid

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_STORE_INTEGRATION") != "1",
    reason="Set RUN_LIVE_STORE_INTEGRATION=1 to use the configured external stores.",
)


def test_falkordb_graph_identity_comparison_matches_persisted_fixture() -> None:
    from app.db.repositories.graph_repository import GraphRepository

    repository = GraphRepository()
    document_id = f"integration-graph-{uuid.uuid4().hex}"
    document = {
        "document_id": document_id,
        "title": "Graph identity integration fixture",
        "source_path": "fixture.txt",
        "mime_type": "text/plain",
        "metadata": {"tenant_id": "integration"},
    }
    parents = [
        {
            "parent_id": f"{document_id}:parent:0",
            "parent_index": 0,
            "metadata": {"heading_path": ["Fixture"]},
        }
    ]
    children = [
        {
            "child_id": f"{document_id}:child:0",
            "document_id": document_id,
            "parent_id": parents[0]["parent_id"],
            "chunk_index": 0,
            "metadata": {"tenant_id": "integration"},
        }
    ]
    entities = [{"name": "Identity Fixture", "type": "entity", "label": "test"}]
    relations = [
        {
            "source": "Identity Fixture",
            "relation": "verifies",
            "target": "Graph Snapshot",
        }
    ]

    try:
        repository.replace_document_graph(
            document,
            parents,
            children,
            entities,
            relations,
        )
        report = repository.compare_document_graph_identity(
            document,
            parents,
            children,
            entities,
            relations,
        )
        assert report["consistent"] is True, report
    finally:
        repository.delete_document_graph(document_id)
