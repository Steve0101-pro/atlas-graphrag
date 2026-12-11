from __future__ import annotations

import math
import os

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_STAGING_SMOKE") != "1"
    and os.environ.get("RUN_LIVE_SMOKE") != "1",
    reason=(
        "Set RUN_STAGING_SMOKE=1 for staging or RUN_LIVE_SMOKE=1 "
        "to explicitly use live-configured services."
    ),
)


@pytest.fixture(autouse=True)
def require_smoke_environment() -> None:
    from app.core.config import settings

    staging_requested = os.environ.get("RUN_STAGING_SMOKE") == "1"
    live_requested = os.environ.get("RUN_LIVE_SMOKE") == "1"
    if staging_requested and live_requested:
        pytest.fail(
            "Choose exactly one of RUN_STAGING_SMOKE or RUN_LIVE_SMOKE."
        )
    if staging_requested and settings.environment.casefold() != "staging":
        pytest.fail(
            "Staging smoke tests require ENVIRONMENT=staging; "
            "no external calls were made."
        )


def test_nvidia_embeddings_return_configured_dimensions() -> None:
    from app.core.config import settings
    from app.ingestion.embeddings.embedder import Embedder

    vector = Embedder().embed_query(
        "Staging smoke test: verify the embedding endpoint."
    )

    assert len(vector) == settings.embed_dim
    assert all(math.isfinite(value) for value in vector)


def test_nvidia_reranker_returns_valid_ordered_candidates() -> None:
    from app.retrieval.reranker import Reranker

    candidates = [
        {"child_chunk_id": "staging-smoke-1", "text": "A synthetic policy passage."},
        {"child_chunk_id": "staging-smoke-2", "text": "An unrelated synthetic passage."},
    ]

    ranked = Reranker().rerank(
        candidates,
        "What does the synthetic policy passage say?",
    )

    assert len(ranked) == len(candidates)
    assert {item["child_chunk_id"] for item in ranked} == {
        "staging-smoke-1",
        "staging-smoke-2",
    }
    assert all(math.isfinite(item["rerank_score"]) for item in ranked)


@pytest.mark.parametrize("model_setting", ["nvidia_primary_model", "nvidia_fallback_model"])
def test_configured_nvidia_generation_models_return_content(
    model_setting: str,
) -> None:
    from app.core.config import settings
    from app.generation.llm import NvidiaLLM

    model_name = getattr(settings, model_setting)
    client = NvidiaLLM(
        primary_model=model_name,
        fallback_model=model_name,
        max_retries=0,
    )
    answer = client.generate(
        "According to the supplied evidence, what is the staging marker?",
        [
            {
                "document_id": "staging-smoke",
                "parent_id": "staging-smoke:parent:0",
                "text": "The staging smoke marker is ORBIT-17.",
                "child_chunk_ids": ["staging-smoke:child:0"],
                "source_spans": [],
                "page_numbers": [],
                "heading_path": ["Smoke test"],
            }
        ],
    )

    assert isinstance(answer, str) and answer.strip()


def test_postgres_read_only_connection_executes_health_query() -> None:
    import psycopg

    from app.core.config import settings

    if not settings.database_url:
        pytest.fail("DATABASE_URL is required for the PostgreSQL smoke test.")

    with psycopg.connect(
        settings.database_url,
        connect_timeout=5,
        options="-c default_transaction_read_only=on",
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            assert cursor.fetchone() == (1,)


def test_pinecone_configured_indexes_exist_with_expected_dimensions() -> None:
    from pinecone import Pinecone

    from app.core.config import settings

    if not settings.pinecone_api_key:
        pytest.fail("PINECONE_API_KEY is required for the Pinecone smoke test.")
    if not settings.pinecone_index_name or not settings.pinecone_fallback_index_name:
        pytest.fail("Both configured Pinecone index names are required.")

    client = Pinecone(api_key=settings.pinecone_api_key)
    existing_names = set(client.list_indexes().names())
    expected_dimensions = {
        settings.pinecone_index_name: settings.embed_dim,
        settings.pinecone_fallback_index_name: settings.pinecone_fallback_dimension,
    }
    missing_names = set(expected_dimensions) - existing_names
    assert not missing_names, f"Configured Pinecone indexes do not exist: {sorted(missing_names)}"

    for index_name, expected_dimension in expected_dimensions.items():
        description = client.describe_index(index_name)
        actual_dimension = (
            description.get("dimension")
            if isinstance(description, dict)
            else getattr(description, "dimension", None)
        )
        assert actual_dimension == expected_dimension, (
            f"Pinecone index {index_name!r} has dimension {actual_dimension}; "
            f"expected {expected_dimension}."
        )
        client.Index(index_name).describe_index_stats()


def test_falkordb_accepts_read_only_graph_query() -> None:
    from app.db.falkordb_client import client

    result = client.graph().ro_query("RETURN 1 AS staging_smoke")
    rows = result.result_set

    assert rows and rows[0][0] == 1
