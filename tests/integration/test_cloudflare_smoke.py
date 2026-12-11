from __future__ import annotations

import math
import os

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_CLOUDFLARE_SMOKE") != "1",
    reason="Set RUN_CLOUDFLARE_SMOKE=1 to call live NVIDIA models through Cloudflare.",
)


@pytest.fixture(autouse=True)
def require_cloudflare_gateway() -> None:
    from app.core.config import settings

    if not settings.cloudflare_ai_gateway_enabled:
        pytest.fail(
            "Cloudflare smoke tests require CLOUDFLARE_AI_GATEWAY_ENABLED=true."
        )


def test_cloudflare_embedding_returns_configured_dimensions() -> None:
    from app.core.config import settings
    from app.ingestion.embeddings.embedder import Embedder

    vector = Embedder().embed_query(
        "Cloudflare smoke test: verify NVIDIA embeddings."
    )

    assert len(vector) == settings.embed_dim
    assert all(math.isfinite(value) for value in vector)


def test_cloudflare_chat_generation_returns_grounded_answer() -> None:
    from app.core.config import settings
    from app.generation.llm import NvidiaLLM

    model_name = settings.nvidia_primary_model
    answer = NvidiaLLM(
        primary_model=model_name,
        fallback_model=model_name,
        max_retries=0,
    ).generate(
        "According to the supplied evidence, what is the smoke marker?",
        [
            {
                "document_id": "cloudflare-smoke",
                "parent_id": "cloudflare-smoke:parent:0",
                "text": "The Cloudflare smoke marker is ORBIT-17.",
                "child_chunk_ids": ["cloudflare-smoke:child:0"],
                "source_spans": [],
                "page_numbers": [],
                "heading_path": ["Smoke test"],
            }
        ],
    )

    assert isinstance(answer, str) and answer.strip()


def test_cloudflare_reranker_returns_valid_ordered_candidates() -> None:
    from app.retrieval.reranker import Reranker

    candidates = [
        {"child_chunk_id": "cloudflare-smoke-1", "text": "A synthetic policy passage."},
        {"child_chunk_id": "cloudflare-smoke-2", "text": "An unrelated synthetic passage."},
    ]

    ranked = Reranker().rerank(
        candidates,
        "What does the synthetic policy passage say?",
    )

    assert len(ranked) == len(candidates)
    assert {item["child_chunk_id"] for item in ranked} == {
        "cloudflare-smoke-1",
        "cloudflare-smoke-2",
    }
    assert all(math.isfinite(item["rerank_score"]) for item in ranked)
