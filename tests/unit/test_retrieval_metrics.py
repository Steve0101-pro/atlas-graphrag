from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from app.evaluation import __main__ as evaluation_cli
from app.evaluation.retrieval_metrics import (
    evaluate_retrieval,
    evaluate_retrieval_cases,
)
from app.evaluation.live_retrieval import retrieve_evaluation_cases


_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "evaluation"
    / "synthetic_retrieval_cases.json"
)


def test_retrieval_metrics_use_document_level_ranking_and_fixed_cutoffs() -> None:
    results = [
        {"document_id": "irrelevant"},
        {"document_id": "relevant-a"},
        {"document_id": "relevant-b"},
        {"document_id": "relevant-a"},
    ]

    metrics = evaluate_retrieval(
        results,
        {"relevant-a": 3, "relevant-b": 1, "not-retrieved": 2},
    )

    assert metrics["precision@5"] == pytest.approx(2 / 5)
    assert metrics["hit_rate@5"] == 1.0
    assert metrics["recall@5"] == pytest.approx(2 / 3)
    assert metrics["recall@10"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx(1 / 2)
    assert metrics["ndcg@10"] == pytest.approx(
        (7 / math.log2(3) + 1 / math.log2(4))
        / (7 + 3 / math.log2(3) + 1 / math.log2(4))
    )
    assert metrics["map@10"] == pytest.approx(((1 / 2) + (2 / 3)) / 3)


def test_retrieval_metrics_return_zero_for_no_relevant_hits() -> None:
    metrics = evaluate_retrieval(
        [{"document_id": "irrelevant"}],
        {"relevant": 1},
    )

    assert metrics["precision@5"] == 0.0
    assert metrics["hit_rate@5"] == 0.0
    assert metrics["recall@5"] == 0.0
    assert metrics["mrr"] == 0.0
    assert metrics["ndcg@10"] == 0.0
    assert metrics["map@10"] == 0.0


@pytest.mark.parametrize(
    ("results", "relevance", "message"),
    [
        ([{"document_id": "doc"}], {}, "At least one relevant document"),
        ([{"document_id": "doc"}], {"doc": -1}, "non-negative"),
        ([{"document_id": "doc"}], {"doc": float("nan")}, "finite"),
        ([{"document_id": ""}], {"doc": 1}, "invalid document_id"),
    ],
)
def test_retrieval_metrics_reject_invalid_inputs(
    results: list[dict[str, Any]],
    relevance: dict[str, float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_retrieval(results, relevance)


def test_synthetic_dataset_runs_and_reports_macro_average() -> None:
    dataset = json.loads(_DATASET_PATH.read_text(encoding="utf-8"))
    report = evaluate_retrieval_cases(dataset["cases"])

    assert report["query_count"] == 3
    assert len(report["per_query"]) == 3
    assert set(report["aggregate"]) == {
        "precision@5",
        "hit_rate@5",
        "mrr",
        "ndcg@10",
        "map@10",
        "recall@5",
        "recall@10",
        "citation_provenance_valid_rate",
    }
    assert report["aggregate"]["hit_rate@5"] == pytest.approx(2 / 3)
    assert report["aggregate"]["citation_provenance_valid_rate"] == 1.0
    assert report["citation_check_count"] == 1


def test_live_retrieval_runner_calls_retriever_with_tenant_and_limits() -> None:
    calls: list[tuple[str, int, bool, str]] = []

    def fake_retrieve(
        query: str,
        *,
        top_k: int,
        include_graph: bool,
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        calls.append((query, top_k, include_graph, tenant_id))
        return [{"document_id": "expected-doc"}]

    cases = [
        {
            "query": "synthetic query",
            "relevance": {"expected-doc": 3},
            "results": [{"document_id": "fixture-only"}],
            "contexts": [{"document_id": "stale-fixture"}],
            "citations": [{"citation_id": "[1]"}],
        }
    ]

    live_cases = retrieve_evaluation_cases(
        cases,
        fake_retrieve,
        tenant_id="tenant-test",
        top_k=10,
        include_graph=False,
    )

    assert calls == [("synthetic query", 10, False, "tenant-test")]
    assert live_cases == [
        {
            "query": "synthetic query",
            "relevance": {"expected-doc": 3},
            "results": [{"document_id": "expected-doc"}],
        }
    ]
    report = evaluate_retrieval_cases(live_cases)
    assert report["per_query"][0]["metrics"]["hit_rate@5"] == 1.0


@pytest.mark.parametrize(
    ("tenant_id", "top_k", "message"),
    [
        (" ", 10, "tenant_id"),
        ("tenant", 0, "top_k"),
        ("tenant", 51, "top_k"),
    ],
)
def test_live_retrieval_runner_rejects_invalid_scope_or_limit(
    tenant_id: str,
    top_k: int,
    message: str,
) -> None:
    def unused_retriever(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        pytest.fail("The retriever must not run for invalid evaluation options.")

    with pytest.raises(ValueError, match=message):
        retrieve_evaluation_cases(
            [{"query": "query", "relevance": {"doc": 1}}],
            unused_retriever,
            tenant_id=tenant_id,
            top_k=top_k,
        )


def test_live_evaluation_cli_closes_retrieval_resources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "evaluation.json"
    dataset_path.write_text(
        json.dumps(
            {
                "cases": [
                    {"query": "query", "relevance": {"doc": 1}},
                ]
            }
        ),
        encoding="utf-8",
    )
    closed: list[bool] = []
    monkeypatch.setattr(
        "app.retrieval.service.retrieve_documents",
        lambda *_args, **_kwargs: [{"document_id": "doc"}],
    )
    monkeypatch.setattr(
        "app.retrieval.service.service.close",
        lambda: closed.append(True),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "app.evaluation",
            "--live",
            "--dataset",
            str(dataset_path),
            "--tenant-id",
            "tenant-a",
        ],
    )

    evaluation_cli.main()

    assert closed == [True]
