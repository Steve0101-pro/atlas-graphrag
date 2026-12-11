from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict):
    query: str
    top_k: int
    include_graph: bool
    tenant_id: str
    results: list[dict[str, Any]]
    contexts: list[dict[str, Any]]
    answer: str
    citations: list[dict[str, Any]]
    needs_review: bool
    pending_tool: dict[str, Any] | None
    tool_calls_used: int