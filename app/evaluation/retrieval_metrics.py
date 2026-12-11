from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from app.evaluation.citation_checks import check_citation_provenance


DEFAULT_RECALL_CUTOFFS = (5, 10)
_PRECISION_CUTOFF = 5
_RANKED_METRIC_CUTOFF = 10


def evaluate_retrieval(
    results: Sequence[Mapping[str, Any]],
    relevance: Mapping[str, float],
    recall_cutoffs: Sequence[int] = DEFAULT_RECALL_CUTOFFS,
) -> dict[str, float]:
    """Evaluate a document ranking against graded document relevance labels."""
    ranked_documents = _unique_document_ids(results)
    grades = _validated_relevance(relevance)
    cutoffs = _validated_cutoffs(recall_cutoffs)
    relevant_ids = {document_id for document_id, grade in grades.items() if grade > 0}
    relevant_rankings = [
        document_id in relevant_ids for document_id in ranked_documents
    ]

    metrics = {
        f"precision@{_PRECISION_CUTOFF}": sum(
            relevant_rankings[:_PRECISION_CUTOFF]
        )
        / _PRECISION_CUTOFF,
        f"hit_rate@{_PRECISION_CUTOFF}": float(
            any(relevant_rankings[:_PRECISION_CUTOFF])
        ),
        "mrr": _reciprocal_rank(relevant_rankings),
        f"ndcg@{_RANKED_METRIC_CUTOFF}": _ndcg_at_k(
            ranked_documents,
            grades,
            _RANKED_METRIC_CUTOFF,
        ),
        f"map@{_RANKED_METRIC_CUTOFF}": _average_precision_at_k(
            relevant_rankings,
            len(relevant_ids),
            _RANKED_METRIC_CUTOFF,
        ),
    }
    for cutoff in cutoffs:
        metrics[f"recall@{cutoff}"] = sum(
            relevant_rankings[:cutoff]
        ) / len(relevant_ids)
    return metrics


def evaluate_retrieval_cases(
    cases: Sequence[Mapping[str, Any]],
    recall_cutoffs: Sequence[int] = DEFAULT_RECALL_CUTOFFS,
) -> dict[str, Any]:
    """Return per-query retrieval metrics and unweighted macro averages."""
    if not cases:
        raise ValueError("At least one evaluation case is required.")

    per_query: list[dict[str, Any]] = []
    citation_reports: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        query = case.get("query")
        results = case.get("results")
        relevance = case.get("relevance")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Evaluation case {index} must include a query.")
        if not isinstance(results, list):
            raise ValueError(f"Evaluation case {index} must include a results list.")
        if not isinstance(relevance, Mapping):
            raise ValueError(f"Evaluation case {index} must include relevance labels.")
        query_report: dict[str, Any] = {
            "query": query,
            "metrics": evaluate_retrieval(results, relevance, recall_cutoffs),
        }
        if "citations" in case or "contexts" in case:
            citations = case.get("citations")
            contexts = case.get("contexts")
            if not isinstance(citations, list) or not isinstance(contexts, list):
                raise ValueError(
                    f"Evaluation case {index} must include citations and contexts lists."
                )
            citation_report = check_citation_provenance(citations, contexts)
            query_report["citation_provenance"] = citation_report
            citation_reports.append(citation_report)
        per_query.append(query_report)

    metric_names = tuple(per_query[0]["metrics"])
    if any(tuple(item["metrics"]) != metric_names for item in per_query):
        raise RuntimeError("Evaluation cases produced inconsistent metric sets.")
    aggregate: dict[str, float] = {
        name: sum(item["metrics"][name] for item in per_query) / len(per_query)
        for name in metric_names
    }
    report: dict[str, Any] = {
        "query_count": len(per_query),
        "aggregate": aggregate,
        "per_query": per_query,
    }
    if citation_reports:
        aggregate["citation_provenance_valid_rate"] = sum(
            report["valid"] for report in citation_reports
        ) / len(citation_reports)
        report["citation_check_count"] = len(citation_reports)
    return report


def _unique_document_ids(results: Sequence[Mapping[str, Any]]) -> list[str]:
    document_ids: list[str] = []
    seen: set[str] = set()
    for index, result in enumerate(results):
        document_id = result.get("document_id")
        if document_id is None:
            continue
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"Result {index} has an invalid document_id.")
        normalized_id = document_id.strip()
        if normalized_id not in seen:
            document_ids.append(normalized_id)
            seen.add(normalized_id)
    return document_ids


def _validated_relevance(relevance: Mapping[str, float]) -> dict[str, float]:
    if not relevance:
        raise ValueError("At least one relevant document label is required.")
    grades: dict[str, float] = {}
    for document_id, grade in relevance.items():
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Relevance labels require non-empty document IDs.")
        if (
            not isinstance(grade, (int, float))
            or isinstance(grade, bool)
            or not math.isfinite(float(grade))
            or grade < 0
        ):
            raise ValueError(
                f"Relevance grade for {document_id!r} must be a finite non-negative number."
            )
        grades[document_id.strip()] = float(grade)
    if not any(grade > 0 for grade in grades.values()):
        raise ValueError("At least one document must have positive relevance.")
    return grades


def _validated_cutoffs(cutoffs: Sequence[int]) -> tuple[int, ...]:
    if not cutoffs:
        raise ValueError("At least one Recall@k cutoff is required.")
    normalized = tuple(dict.fromkeys(cutoffs))
    if any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in normalized):
        raise ValueError("Recall@k cutoffs must be positive integers.")
    return normalized


def _reciprocal_rank(relevant_rankings: Sequence[bool]) -> float:
    for rank, is_relevant in enumerate(relevant_rankings, start=1):
        if is_relevant:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(
    ranked_documents: Sequence[str],
    grades: Mapping[str, float],
    k: int,
) -> float:
    def gain(grade: float) -> float:
        return (2**grade - 1) if grade > 0 else 0.0

    dcg = sum(
        gain(grades.get(document_id, 0.0)) / math.log2(rank + 1)
        for rank, document_id in enumerate(ranked_documents[:k], start=1)
    )
    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    ideal_dcg = sum(
        gain(grade) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / ideal_dcg if ideal_dcg else 0.0


def _average_precision_at_k(
    relevant_rankings: Sequence[bool],
    total_relevant: int,
    k: int,
) -> float:
    denominator = min(total_relevant, k)
    if denominator == 0:
        return 0.0
    relevant_seen = 0
    precision_sum = 0.0
    for rank, is_relevant in enumerate(relevant_rankings[:k], start=1):
        if is_relevant:
            relevant_seen += 1
            precision_sum += relevant_seen / rank
    return precision_sum / denominator