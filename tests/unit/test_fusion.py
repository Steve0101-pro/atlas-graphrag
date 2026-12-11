from __future__ import annotations

import pytest

from app.retrieval.fusion import (
    legacy_max_score_fusion,
    reciprocal_rank_fusion,
)


def test_rrf_deduplicates_by_child_chunk_id_and_preserves_context_metadata() -> None:
    dense = [
        {
            "child_chunk_id": "child-a",
            "child_id": "child-a",
            "document_id": "doc-a",
            "parent_id": "parent-a",
            "score": 0.91,
            "metadata": {"tenant_id": "tenant-a"},
            "source_spans": [{"page_number": 2}],
        },
        {"child_chunk_id": "child-a", "score": 0.8},
    ]
    bm25 = [
        {
            "child_chunk_id": "child-a",
            "document_id": "doc-a",
            "parent_id": "parent-a",
            "score": 4.2,
            "metadata": {"tenant_id": "unexpected", "section": "Security"},
            "source_spans": [{"page_number": 2}],
        }
    ]

    fused = reciprocal_rank_fusion(dense, bm25, rank_constant=10)

    assert len(fused) == 1
    assert fused[0]["child_chunk_id"] == "child-a"
    assert fused[0]["score"] == pytest.approx((1 / 11) + (1 / 11))
    assert fused[0]["final_score"] == fused[0]["score"]
    assert fused[0]["retrieval_sources"] == ["dense", "bm25"]
    assert fused[0]["document_id"] == "doc-a"
    assert fused[0]["parent_id"] == "parent-a"
    assert fused[0]["metadata"] == {
        "tenant_id": "tenant-a",
        "section": "Security",
    }
    assert fused[0]["source_spans"] == [{"page_number": 2}]


def test_rrf_ranks_consensus_results_above_single_list_hits() -> None:
    dense = [
        {"child_chunk_id": "consensus", "document_id": "doc-1", "score": 0.8},
        {"child_chunk_id": "dense-only", "document_id": "doc-2", "score": 0.7},
    ]
    bm25 = [
        {"child_chunk_id": "consensus", "document_id": "doc-1", "score": 5.0},
        {"child_chunk_id": "bm25-only", "document_id": "doc-3", "score": 4.0},
    ]

    fused = reciprocal_rank_fusion(dense, bm25, rank_constant=10)

    assert [item["child_chunk_id"] for item in fused] == [
        "consensus",
        "dense-only",
        "bm25-only",
    ]
    assert fused[0]["score"] == pytest.approx(2 / 11)
    assert fused[1]["score"] == pytest.approx(1 / 12)
    assert fused[2]["score"] == pytest.approx(1 / 12)


def test_rrf_keeps_results_missing_from_one_retriever() -> None:
    dense = [{"child_chunk_id": "dense-only", "score": 0.9}]
    bm25 = [
        {"child_chunk_id": "bm25-first", "score": 3.2},
        {"child_chunk_id": "bm25-second", "score": 2.1},
    ]

    fused = reciprocal_rank_fusion(dense, bm25, rank_constant=10)

    assert {item["child_chunk_id"] for item in fused} == {
        "dense-only",
        "bm25-first",
        "bm25-second",
    }
    assert fused[0]["child_chunk_id"] == "dense-only"
    assert fused[0]["retrieval_sources"] == ["dense"]
    assert fused[1]["retrieval_sources"] == ["bm25"]


@pytest.mark.parametrize(
    ("dense", "bm25"),
    [
        ([], []),
        ([], [{"child_chunk_id": "bm25-only", "score": 1.0}]),
        ([{"child_chunk_id": "dense-only", "score": 1.0}], []),
    ],
)
def test_rrf_handles_empty_retrieval_lists(
    dense: list[dict[str, object]],
    bm25: list[dict[str, object]],
) -> None:
    fused = reciprocal_rank_fusion(dense, bm25)

    assert len(fused) == len(dense) + len(bm25)


def test_legacy_max_fusion_is_available_as_rollback_path() -> None:
    fused = legacy_max_score_fusion(
        [{"child_id": "child-a", "score": 0.4}],
        [{"chunk_id": "child-a", "score": 0.8}],
    )

    assert len(fused) == 1
    assert fused[0]["child_chunk_id"] == "child-a"
    assert fused[0]["score"] == 0.8