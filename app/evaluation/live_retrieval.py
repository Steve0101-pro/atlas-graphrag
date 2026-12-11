from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any


Retriever = Callable[..., list[dict[str, Any]]]


def retrieve_evaluation_cases(
    cases: Sequence[Mapping[str, Any]],
    retriever: Retriever,
    *,
    tenant_id: str,
    top_k: int = 10,
    include_graph: bool = True,
) -> list[dict[str, Any]]:
    """Run each evaluation query through retrieval without answer generation."""
    if not tenant_id.strip():
        raise ValueError("A non-empty tenant_id is required for live evaluation.")
    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50.")
    if not cases:
        raise ValueError("At least one evaluation case is required.")

    retrieved_cases: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        query = case.get("query")
        relevance = case.get("relevance")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Evaluation case {index} must include a query.")
        if not isinstance(relevance, Mapping):
            raise ValueError(f"Evaluation case {index} must include relevance labels.")

        results = retriever(
            query,
            top_k=top_k,
            include_graph=include_graph,
            tenant_id=tenant_id,
        )
        retrieved_cases.append(
            {
                "query": query,
                "relevance": dict(relevance),
                "results": results,
            }
        )
    return retrieved_cases
