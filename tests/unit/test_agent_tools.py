from __future__ import annotations

from typing import Any

import pytest

from app.agents.state import AgentState
from app.agents.tools import TOOL_DEFINITIONS, execute_tool_call


def _state(**overrides: Any) -> AgentState:
    state: AgentState = {
        "query": "question",
        "top_k": 5,
        "include_graph": False,
        "tenant_id": "tenant-1",
        "results": [],
        "contexts": [],
        "answer": "",
        "citations": [],
        "needs_review": False,
        "pending_tool": None,
        "tool_calls_used": 0,
    }
    return {**state, **overrides}


def test_search_tool_is_allow_listed_and_uses_request_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int, bool, str]] = []
    result = {
        "child_chunk_id": "child-1",
        "document_id": "doc-1",
        "parent_id": "parent-1",
        "parent_text": "Matched parent",
    }

    def fake_retrieve(
        query: str,
        *,
        top_k: int,
        include_graph: bool,
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        calls.append((query, top_k, include_graph, tenant_id))
        return [result]

    monkeypatch.setattr("app.agents.tools.retrieve_documents", fake_retrieve)

    output = execute_tool_call(
        {
            "name": "search_knowledge_base",
            "arguments": '{"query":"  relevant policy  "}',
        },
        _state(),
    )

    assert calls == [("relevant policy", 5, False, "tenant-1")]
    assert output["results"] == [result]
    assert output["contexts"][0]["parent_id"] == "parent-1"
    assert [definition["function"]["name"] for definition in TOOL_DEFINITIONS] == [
        "search_knowledge_base"
    ]


@pytest.mark.parametrize(
    ("tool_call", "error"),
    [
        (
            {"name": "delete_document", "arguments": {"query": "policy"}},
            "not allow-listed",
        ),
        (
            {"name": "search_knowledge_base", "arguments": '{"query":'},
            "valid JSON",
        ),
        (
            {
                "name": "search_knowledge_base",
                "arguments": {"query": "policy", "tenant_id": "other"},
            },
            "only a string query",
        ),
        (
            {"name": "search_knowledge_base", "arguments": {"query": " "}},
            "1 to 1000 characters",
        ),
        (
            {"name": "search_knowledge_base", "arguments": {"query": "x" * 1001}},
            "1 to 1000 characters",
        ),
    ],
)
def test_search_tool_rejects_untrusted_or_invalid_arguments(
    tool_call: dict[str, Any],
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        execute_tool_call(tool_call, _state())


def test_search_tool_enforces_single_execution_limit() -> None:
    with pytest.raises(RuntimeError, match="execution limit"):
        execute_tool_call(
            {
                "name": "search_knowledge_base",
                "arguments": {"query": "policy"},
            },
            _state(tool_calls_used=1),
        )


def test_search_tool_rejects_out_of_range_top_k() -> None:
    with pytest.raises(ValueError, match="top_k must be between 1 and 20"):
        execute_tool_call(
            {
                "name": "search_knowledge_base",
                "arguments": {"query": "policy"},
            },
            _state(top_k=21),
        )
