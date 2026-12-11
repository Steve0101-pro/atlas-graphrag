from __future__ import annotations

import logging
from typing import Any

from app.agents.state import AgentState
from app.agents.tools import execute_tool_call
from app.generation.citations import build_citations
from app.generation.llm import generate_text, request_tool_decision
from app.retrieval.context import assemble_parent_contexts
from app.retrieval.service import retrieve_documents

LOGGER = logging.getLogger(__name__)
_UNCITED_ANSWER = (
    "I couldn't provide a sufficiently cited answer from the available sources. "
    "This response needs human review."
)


def retrieve_node(state: AgentState) -> dict[str, Any]:
    results = retrieve_documents(
        state["query"],
        top_k=state["top_k"],
        include_graph=state["include_graph"],
        tenant_id=state["tenant_id"],
    )
    return {
        "results": results,
        "contexts": assemble_parent_contexts(results),
    }


def generate_node(state: AgentState) -> dict[str, Any]:
    contexts = state["contexts"]
    if not contexts:
        return {
            "answer": "I couldn't find relevant information to answer this question.",
            "citations": [],
            "needs_review": False,
        }

    answer = generate_text(state["query"], contexts, state["tenant_id"])
    return _validate_citations(state["query"], contexts, answer, state["tenant_id"])


def tool_decision_node(state: AgentState) -> dict[str, Any]:
    contexts = state["contexts"]
    if not contexts:
        return {
            "answer": "I couldn't find relevant information to answer this question.",
            "citations": [],
            "needs_review": False,
            "pending_tool": None,
        }

    decision = request_tool_decision(state["query"], contexts)
    tool_call = decision.get("tool_call")
    if tool_call is not None:
        return {"pending_tool": tool_call}

    answer = decision.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("The generation model returned neither an answer nor a tool call.")
    return {
        **_validate_citations(state["query"], contexts, answer, state["tenant_id"]),
        "pending_tool": None,
    }


def execute_tool_node(state: AgentState) -> dict[str, Any]:
    tool_call = state["pending_tool"]
    if tool_call is None:
        raise RuntimeError("The agent tool node was reached without a pending tool call.")
    tool_result = execute_tool_call(tool_call, state)

    results = list(state["results"])
    for result in tool_result["results"]:
        if result not in results:
            results.append(result)
    return {
        "results": results,
        "contexts": assemble_parent_contexts(results),
        "pending_tool": None,
        "tool_calls_used": state["tool_calls_used"] + 1,
    }


def _validate_citations(
    query: str,
    contexts: list[dict[str, Any]],
    answer: str,
    tenant_id: str,
) -> dict[str, Any]:
    try:
        citations = build_citations(answer, contexts)
    except ValueError:
        citations = []

    if citations:
        return {
            "answer": answer,
            "citations": citations,
            "needs_review": False,
        }

    LOGGER.warning(
        "Generated answer had no valid citations; retrying once with citation repair."
    )
    repaired_answer = generate_text(
        query,
        contexts,
        tenant_id,
        citation_repair=True,
    )
    try:
        repaired_citations = build_citations(repaired_answer, contexts)
    except ValueError:
        repaired_citations = []

    if repaired_citations:
        return {
            "answer": repaired_answer,
            "citations": repaired_citations,
            "needs_review": False,
        }

    LOGGER.warning(
        "Citation repair did not produce valid citations; marking answer for review."
    )
    return {
        "answer": _UNCITED_ANSWER,
        "citations": [],
        "needs_review": True,
    }