from __future__ import annotations

import json
from typing import Any

from app.agents.state import AgentState
from app.retrieval.context import assemble_parent_contexts
from app.retrieval.service import retrieve_documents


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search the read-only knowledge base for additional evidence "
                "relevant to the user's question."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A focused search query.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
]


def execute_tool_call(
    tool_call: dict[str, Any],
    state: AgentState,
) -> dict[str, Any]:
    if tool_call.get("name") != "search_knowledge_base":
        raise ValueError("The requested agent tool is not allow-listed.")
    if state["tool_calls_used"] >= 1:
        raise RuntimeError("The agent tool execution limit has been reached.")

    arguments = tool_call.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise ValueError("The search tool arguments must be valid JSON.") from error
    if (
        not isinstance(arguments, dict)
        or set(arguments) != {"query"}
        or not isinstance(arguments["query"], str)
    ):
        raise ValueError("The search tool requires only a string query argument.")

    query = arguments["query"].strip()
    if not query or len(query) > 1000:
        raise ValueError("The search tool query must contain 1 to 1000 characters.")
    top_k = state["top_k"]
    if not 1 <= top_k <= 20:
        raise ValueError("The search tool top_k must be between 1 and 20.")

    results = retrieve_documents(
        query,
        top_k=top_k,
        include_graph=state["include_graph"],
        tenant_id=state["tenant_id"],
    )
    return {
        "results": results,
        "contexts": assemble_parent_contexts(results),
    }