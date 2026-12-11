from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def reciprocal_rank_fusion(
    dense_results: Sequence[Mapping[str, Any]],
    bm25_results: Sequence[Mapping[str, Any]],
    *,
    rank_constant: int = 60,
) -> list[dict[str, Any]]:
    if rank_constant < 1:
        raise ValueError("RRF rank_constant must be a positive integer.")

    fused: dict[str, dict[str, Any]] = {}
    seen_by_source: tuple[set[str], set[str]] = (set(), set())
    ranked_lists = (dense_results, bm25_results)

    for source_name, results, seen_ids in zip(
        ("dense", "bm25"),
        ranked_lists,
        seen_by_source,
    ):
        for rank, result in enumerate(results, start=1):
            child_chunk_id = _child_chunk_id(result)
            if child_chunk_id in seen_ids:
                continue
            seen_ids.add(child_chunk_id)

            existing = fused.get(child_chunk_id)
            if existing is None:
                existing = dict(result)
                existing["child_chunk_id"] = child_chunk_id
                existing["_retrieval_sources"] = []
                existing["_rrf_score"] = 0.0
                fused[child_chunk_id] = existing
            else:
                _merge_preserved_fields(existing, result)

            existing["_rrf_score"] += 1.0 / (rank_constant + rank)
            sources = existing["_retrieval_sources"]
            if source_name not in sources:
                sources.append(source_name)

    ranked = sorted(
        fused.values(),
        key=lambda item: item["_rrf_score"],
        reverse=True,
    )
    for item in ranked:
        score = float(item.pop("_rrf_score"))
        item["score"] = score
        item["final_score"] = score
        item["retrieval_sources"] = item.pop("_retrieval_sources")
    return ranked


def legacy_max_score_fusion(
    dense_results: Sequence[Mapping[str, Any]],
    bm25_results: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the former raw-score merge available for validation rollback."""
    combined: dict[str, dict[str, Any]] = {}
    for result in (*dense_results, *bm25_results):
        child_chunk_id = _child_chunk_id(result)
        previous = combined.get(child_chunk_id)
        score = float(result.get("score", 0.0))
        if previous is None:
            combined[child_chunk_id] = {
                **result,
                "child_chunk_id": child_chunk_id,
                "score": score,
            }
        else:
            _merge_preserved_fields(previous, result)
            previous["score"] = max(float(previous.get("score", 0.0)), score)
    return list(combined.values())


def _child_chunk_id(result: Mapping[str, Any]) -> str:
    for key in ("child_chunk_id", "child_id", "chunk_id"):
        value = result.get(key)
        if value is not None and str(value).strip():
            return str(value)
    raise ValueError("Retrieval result is missing its child_chunk_id.")


def _merge_preserved_fields(
    target: dict[str, Any],
    incoming: Mapping[str, Any],
) -> None:
    for key, value in incoming.items():
        if key == "metadata" and isinstance(value, Mapping):
            previous_metadata = target.get(key)
            target[key] = {
                **value,
                **(previous_metadata if isinstance(previous_metadata, Mapping) else {}),
            }
        elif key not in target or target[key] is None or target[key] == "":
            target[key] = value