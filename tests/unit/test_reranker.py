from __future__ import annotations

from typing import Any

import pytest

from app.retrieval.reranker import Reranker


class _Response:
    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self.payload


def test_nvidia_reranker_sends_documented_request_and_preserves_candidate_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request: dict[str, Any] = {}

    def post(url: str, **kwargs: Any) -> _Response:
        request["url"] = url
        request.update(kwargs)
        return _Response(
            {
                "rankings": [
                    {"index": 1, "logit": 3.25},
                    {"index": 0, "logit": -0.5},
                ]
            }
        )

    monkeypatch.setattr("app.retrieval.reranker.httpx.post", post)
    reranker = Reranker(
        model_name="nvidia/nemotron-3.5-rerank-8b",
        api_key="test-key",
        base_url="https://ai.api.nvidia.com/v1",
    )
    results = [
        {
            "child_chunk_id": "child-a",
            "document_id": "doc-a",
            "parent_id": "parent-a",
            "text": "First candidate text.",
            "score": 0.03,
            "metadata": {"tenant_id": "tenant-a"},
            "source_spans": [{"page_number": 1}],
        },
        {
            "child_chunk_id": "child-b",
            "document_id": "doc-b",
            "parent_id": "parent-b",
            "text": "Second candidate text.",
            "score": 0.02,
            "metadata": {"tenant_id": "tenant-b"},
            "source_spans": [{"page_number": 3}],
        },
    ]

    ranked = reranker.rerank(results, "Which candidate is relevant?")

    assert request["url"] == (
        "https://ai.api.nvidia.com/v1/retrieval/"
        "nvidia/nemotron-3.5-rerank-8b/reranking"
    )
    assert request["headers"] == {"Authorization": "Bearer test-key"}
    assert request["json"] == {
        "model": "nvidia/nemotron-3.5-rerank-8b",
        "query": {"text": "Which candidate is relevant?"},
        "passages": [
            {"text": "First candidate text."},
            {"text": "Second candidate text."},
        ],
        "truncate": "NONE",
    }
    assert [item["child_chunk_id"] for item in ranked] == ["child-b", "child-a"]
    assert ranked[0]["rerank_score"] == 3.25
    assert ranked[0]["final_score"] == 3.25
    assert ranked[0]["score"] == 0.02
    assert ranked[0]["document_id"] == "doc-b"
    assert ranked[0]["parent_id"] == "parent-b"
    assert ranked[0]["metadata"] == {"tenant_id": "tenant-b"}
    assert ranked[0]["source_spans"] == [{"page_number": 3}]


def test_nvidia_reranker_supports_graph_results_without_text_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request: dict[str, Any] = {}

    def post(_: str, **kwargs: Any) -> _Response:
        request.update(kwargs)
        return _Response({"rankings": [{"index": 0, "logit": 1.0}]})

    monkeypatch.setattr("app.retrieval.reranker.httpx.post", post)
    reranker = Reranker(api_key="test-key")

    ranked = reranker.rerank(
        [{"name": "Policy", "type": "entity", "label": "concept"}],
        "policy",
    )

    assert request["json"]["passages"] == [
        {"text": "Policy entity concept"}
    ]
    assert ranked[0]["name"] == "Policy"


@pytest.mark.parametrize(
    "payload",
    [
        {"rankings": [{"index": 0, "logit": 1.0}]},
        {
            "rankings": [
                {"index": 0, "logit": 1.0},
                {"index": 0, "logit": 0.0},
            ]
        },
        {
            "rankings": [
                {"index": 0, "logit": float("nan")},
                {"index": 1, "logit": 0.0},
            ]
        },
    ],
)
def test_nvidia_reranker_rejects_incomplete_or_invalid_indices_and_scores(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
) -> None:
    monkeypatch.setattr(
        "app.retrieval.reranker.httpx.post",
        lambda *_args, **_kwargs: _Response(payload),
    )

    with pytest.raises(ValueError):
        Reranker(api_key="test-key").rerank(
            [{"text": "first"}, {"text": "second"}],
            "query",
        )


def test_nvidia_reranker_surfaces_provider_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_request(*_: Any, **__: Any) -> None:
        raise RuntimeError("NVIDIA reranking unavailable.")

    monkeypatch.setattr("app.retrieval.reranker.httpx.post", fail_request)

    with pytest.raises(RuntimeError, match="NVIDIA reranking unavailable"):
        Reranker(api_key="test-key").rerank([{"text": "candidate"}], "query")


def test_nvidia_reranker_does_not_call_provider_for_empty_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_request(*_: Any, **__: Any) -> None:
        raise AssertionError("The provider should not be called for empty results.")

    monkeypatch.setattr("app.retrieval.reranker.httpx.post", fail_request)

    assert Reranker(api_key="test-key").rerank([], "query") == []


def test_nvidia_reranker_requires_credentials_and_enforces_passage_limit() -> None:
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        Reranker(api_key="").rerank([{"text": "candidate"}], "query")

    with pytest.raises(ValueError, match="at most 512"):
        Reranker(api_key="test-key").rerank(
            [{"text": "candidate"}] * 513,
            "query",
        )
