from __future__ import annotations

from typing import Any

import pytest

from app.api.routes import query as query_route
from app.core.auth import AuthenticatedPrincipal
from app.retrieval.context import assemble_parent_contexts
from app.schemas.query import QueryRequest


_PRINCIPAL = AuthenticatedPrincipal(subject="auth0|user-1", tenant_id="org_test")


def test_parent_contexts_deduplicate_parent_text_and_accumulate_child_provenance() -> None:
    results = [
        {
            "child_chunk_id": "child-1",
            "document_id": "doc-1",
            "parent_id": "parent-1",
            "text": "first child",
            "parent_text": "The complete parent context.",
            "parent_metadata": {"heading_path": ["Security"]},
            "source_spans": [{"page_number": 1, "start_offset": 0, "end_offset": 11}],
            "page_numbers": [1],
            "heading_path": ["Security"],
        },
        {
            "child_id": "child-2",
            "document_id": "doc-1",
            "parent_id": "parent-1",
            "text": "second child",
            "parent_text": "The complete parent context.",
            "parent_metadata": {"heading_path": ["Security"]},
            "source_spans": [{"page_number": 2, "start_offset": 0, "end_offset": 12}],
            "page_numbers": [2],
            "heading_path": ["Security"],
        },
        {
            "child_chunk_id": "child-3",
            "document_id": "doc-2",
            "parent_id": "parent-1",
            "parent_text": "A different document's parent.",
            "source_spans": [{"page_number": 3}],
            "page_numbers": [3],
        },
    ]

    contexts = assemble_parent_contexts(results)

    assert len(contexts) == 2
    assert contexts[0] == {
        "document_id": "doc-1",
        "parent_id": "parent-1",
        "text": "The complete parent context.",
        "parent_metadata": {"heading_path": ["Security"]},
        "child_chunk_ids": ["child-1", "child-2"],
        "source_spans": [
            {"page_number": 1, "start_offset": 0, "end_offset": 11},
            {"page_number": 2, "start_offset": 0, "end_offset": 12},
        ],
        "page_numbers": [1, 2],
        "heading_path": ["Security"],
    }
    assert contexts[1]["document_id"] == "doc-2"
    assert contexts[1]["text"] == "A different document's parent."
    assert contexts[1]["child_chunk_ids"] == ["child-3"]


def test_parent_context_assembly_ignores_graph_and_incomplete_results() -> None:
    assert assemble_parent_contexts(
        [
            {"kind": "entity", "name": "Policy"},
            {
                "child_chunk_id": "child-without-parent",
                "document_id": "doc-1",
                "text": "child",
            },
            {
                "child_chunk_id": "child-without-context",
                "document_id": "doc-1",
                "parent_id": "parent-1",
                "parent_text": "",
            },
        ]
    ) == []


def test_parent_context_assembly_rejects_conflicting_parent_content() -> None:
    common = {
        "document_id": "doc-1",
        "parent_id": "parent-1",
    }
    with pytest.raises(RuntimeError, match="Conflicting parent text"):
        assemble_parent_contexts(
            [
                {
                    **common,
                    "child_chunk_id": "child-1",
                    "parent_text": "version one",
                },
                {
                    **common,
                    "child_chunk_id": "child-2",
                    "parent_text": "version two",
                },
            ]
        )


def test_query_response_adds_parent_contexts_without_changing_hit_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(query_route, "_admit_query", lambda: None)
    monkeypatch.setattr(query_route, "_cached_query_response", lambda *_args: None)
    monkeypatch.setattr(
        query_route,
        "_store_query_response",
        lambda *_args, **_kwargs: None,
    )
    results: list[dict[str, Any]] = [
        {
            "child_chunk_id": "child-1",
            "document_id": "doc-1",
            "parent_id": "parent-1",
            "parent_text": "Parent context",
            "source_spans": [{"page_number": 1}],
        }
    ]
    monkeypatch.setattr(
        query_route,
        "run_agent",
        lambda *_args, **_kwargs: {
            "results": results,
            "contexts": assemble_parent_contexts(results),
            "answer": "A supported answer [1].",
            "citations": [{"citation_id": "[1]", "document_id": "doc-1"}],
            "needs_review": False,
            "pending_tool": None,
            "tool_calls_used": 0,
        },
    )

    response = query_route.query_documents(
        QueryRequest(query="question"),
        principal=_PRINCIPAL,
    )

    assert response["results"] is results
    assert response["contexts"] == [
        {
            "document_id": "doc-1",
            "parent_id": "parent-1",
            "text": "Parent context",
            "parent_metadata": {},
            "child_chunk_ids": ["child-1"],
            "source_spans": [{"page_number": 1}],
            "page_numbers": [],
            "heading_path": [],
        }
    ]
    assert response["answer"] == "A supported answer [1]."
    assert response["citations"] == [
        {"citation_id": "[1]", "document_id": "doc-1"}
    ]
    assert response["needs_review"] is False


def test_query_returns_cached_response_without_rate_slot_or_model_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cached = {
        "results": [],
        "contexts": [],
        "answer": "Cached answer.",
        "citations": [],
    }
    monkeypatch.setattr(
        query_route,
        "_cached_query_response",
        lambda *_args: dict(cached),
    )
    monkeypatch.setattr(
        query_route,
        "_admit_query",
        lambda: pytest.fail("A cache hit should not consume a processing slot."),
    )
    monkeypatch.setattr(
        query_route,
        "run_agent",
        lambda *_args, **_kwargs: pytest.fail("A cache hit must not invoke retrieval."),
    )

    response = query_route.query_documents(
        QueryRequest(query="question"),
        principal=_PRINCIPAL,
    )

    assert response == {**cached, "query": "question", "cache": "hit"}
