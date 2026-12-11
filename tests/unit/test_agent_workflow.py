from __future__ import annotations

from typing import Any

import pytest

from app.agents import nodes
from app.agents.workflow import run_agent


def test_agent_workflow_propagates_query_options_and_retrieval_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results: list[dict[str, Any]] = [
        {
            "child_chunk_id": "child-1",
            "document_id": "doc-1",
            "parent_id": "parent-1",
            "parent_text": "Parent context",
        }
    ]
    calls: list[tuple[str, int, bool, str]] = []

    def fake_retrieve_documents(
        query: str,
        top_k: int,
        include_graph: bool,
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        calls.append((query, top_k, include_graph, tenant_id))
        return results

    monkeypatch.setattr(nodes, "retrieve_documents", fake_retrieve_documents)
    monkeypatch.setattr(
        nodes,
        "request_tool_decision",
        lambda *_args, **_kwargs: {"answer": "Answer [1]"},
    )

    state = run_agent(
        "question",
        top_k=7,
        include_graph=False,
        tenant_id="tenant-1",
    )

    assert calls == [("question", 7, False, "tenant-1")]
    assert state["query"] == "question"
    assert state["results"] is results
    assert state["contexts"][0]["parent_id"] == "parent-1"
    assert state["answer"] == "Answer [1]"
    assert state["citations"][0]["citation_id"] == "[1]"


def test_agent_workflow_returns_empty_results_and_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nodes, "retrieve_documents", lambda *_args, **_kwargs: [])

    state = run_agent("question")

    assert state["results"] == []
    assert state["contexts"] == []
    assert state["answer"] == "I couldn't find relevant information to answer this question."
    assert state["citations"] == []


def test_agent_workflow_surfaces_retrieval_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_retrieval(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("retrieval unavailable")

    monkeypatch.setattr(nodes, "retrieve_documents", fail_retrieval)

    with pytest.raises(RuntimeError, match="retrieval unavailable"):
        run_agent("question")


def test_agent_workflow_executes_one_read_only_tool_and_generates_from_merged_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_result: dict[str, Any] = {
        "child_chunk_id": "child-1",
        "document_id": "doc-1",
        "parent_id": "parent-1",
        "parent_text": "Initial context",
    }
    second_result: dict[str, Any] = {
        "child_chunk_id": "child-2",
        "document_id": "doc-2",
        "parent_id": "parent-2",
        "parent_text": "Additional context",
    }
    retrieval_calls: list[tuple[str, str]] = []

    def fake_retrieve(
        query: str,
        *,
        top_k: int,
        include_graph: bool,
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        retrieval_calls.append((query, tenant_id))
        if query == "question":
            return [first_result]
        assert top_k == 5
        assert include_graph is True
        return [second_result]

    def fake_generate(
        query: str,
        contexts: list[dict[str, Any]],
        tenant_id: str,
    ) -> str:
        assert query == "question"
        assert tenant_id == "tenant-7"
        assert [context["parent_id"] for context in contexts] == [
            "parent-1",
            "parent-2",
        ]
        return "Additional evidence supports this [2]."

    monkeypatch.setattr(nodes, "retrieve_documents", fake_retrieve)
    monkeypatch.setattr("app.agents.tools.retrieve_documents", fake_retrieve)
    monkeypatch.setattr(
        nodes,
        "request_tool_decision",
        lambda *_args, **_kwargs: {
            "tool_call": {
                "name": "search_knowledge_base",
                "arguments": {"query": "additional evidence"},
            }
        },
    )
    monkeypatch.setattr(nodes, "generate_text", fake_generate)

    state = run_agent("question", tenant_id="tenant-7")

    assert retrieval_calls == [
        ("question", "tenant-7"),
        ("additional evidence", "tenant-7"),
    ]
    assert state["tool_calls_used"] == 1
    assert len(state["results"]) == 2
    assert state["citations"][0]["document_id"] == "doc-2"


def test_agent_workflow_does_not_call_tool_when_model_returns_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = [
        {
            "child_chunk_id": "child-1",
            "document_id": "doc-1",
            "parent_id": "parent-1",
            "parent_text": "Context",
        }
    ]
    monkeypatch.setattr(nodes, "retrieve_documents", lambda *_args, **_kwargs: results)
    monkeypatch.setattr(
        nodes,
        "request_tool_decision",
        lambda *_args, **_kwargs: {"answer": "Direct answer [1]."},
    )
    monkeypatch.setattr(
        nodes,
        "generate_text",
        lambda *_args, **_kwargs: pytest.fail("unexpected second generation call"),
    )

    state = run_agent("question")

    assert state["answer"] == "Direct answer [1]."
    assert state["tool_calls_used"] == 0


def test_agent_retries_uncited_direct_answer_once_and_returns_cited_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = [
        {
            "child_chunk_id": "child-1",
            "document_id": "doc-1",
            "parent_id": "parent-1",
            "parent_text": "The policy requires MFA.",
        }
    ]
    repair_calls: list[bool] = []

    def fake_generate(
        _query: str,
        _contexts: list[dict[str, Any]],
        _tenant_id: str,
        *,
        citation_repair: bool = False,
    ) -> str:
        repair_calls.append(citation_repair)
        return "MFA is required [1]." if citation_repair else "MFA is required."

    monkeypatch.setattr(nodes, "retrieve_documents", lambda *_args, **_kwargs: results)
    monkeypatch.setattr(
        nodes,
        "request_tool_decision",
        lambda *_args, **_kwargs: {"answer": "MFA is required."},
    )
    monkeypatch.setattr(nodes, "generate_text", fake_generate)

    state = run_agent("Does it require MFA?")

    assert repair_calls == [True]
    assert state["answer"] == "MFA is required [1]."
    assert state["citations"][0]["document_id"] == "doc-1"
    assert state["needs_review"] is False


def test_agent_marks_uncited_answer_for_review_after_repair_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = [
        {
            "child_chunk_id": "child-1",
            "document_id": "doc-1",
            "parent_id": "parent-1",
            "parent_text": "The policy requires MFA.",
        }
    ]
    repair_calls: list[bool] = []

    def fake_generate(
        _query: str,
        _contexts: list[dict[str, Any]],
        _tenant_id: str,
        *,
        citation_repair: bool = False,
    ) -> str:
        repair_calls.append(citation_repair)
        return "MFA is required." if not citation_repair else "MFA is mandatory."

    monkeypatch.setattr(nodes, "retrieve_documents", lambda *_args, **_kwargs: results)
    monkeypatch.setattr(
        nodes,
        "request_tool_decision",
        lambda *_args, **_kwargs: {"answer": "MFA is required."},
    )
    monkeypatch.setattr(nodes, "generate_text", fake_generate)

    state = run_agent("Does it require MFA?")

    assert repair_calls == [True]
    assert state["answer"] == (
        "I couldn't provide a sufficiently cited answer from the available sources. "
        "This response needs human review."
    )
    assert state["citations"] == []
    assert state["needs_review"] is True


def test_post_tool_generation_uses_citation_repair_when_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_result = {
        "child_chunk_id": "child-1",
        "document_id": "doc-1",
        "parent_id": "parent-1",
        "parent_text": "Initial context",
    }
    second_result = {
        "child_chunk_id": "child-2",
        "document_id": "doc-2",
        "parent_id": "parent-2",
        "parent_text": "Additional context",
    }
    repair_calls: list[bool] = []

    def fake_retrieve(
        query: str,
        *,
        top_k: int,
        include_graph: bool,
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        del top_k, include_graph, tenant_id
        return [first_result] if query == "question" else [second_result]

    def fake_generate(
        _query: str,
        _contexts: list[dict[str, Any]],
        _tenant_id: str,
        *,
        citation_repair: bool = False,
    ) -> str:
        repair_calls.append(citation_repair)
        return "Additional evidence supports this [2]." if citation_repair else (
            "Additional evidence supports this."
        )

    monkeypatch.setattr(nodes, "retrieve_documents", fake_retrieve)
    monkeypatch.setattr("app.agents.tools.retrieve_documents", fake_retrieve)
    monkeypatch.setattr(
        nodes,
        "request_tool_decision",
        lambda *_args, **_kwargs: {
            "tool_call": {
                "name": "search_knowledge_base",
                "arguments": {"query": "additional evidence"},
            }
        },
    )
    monkeypatch.setattr(nodes, "generate_text", fake_generate)

    state = run_agent("question")

    assert repair_calls == [False, True]
    assert state["answer"] == "Additional evidence supports this [2]."
    assert state["citations"][0]["document_id"] == "doc-2"
    assert state["needs_review"] is False
