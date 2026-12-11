from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.nodes import (
    execute_tool_node,
    generate_node,
    retrieve_node,
    tool_decision_node,
)
from app.agents.state import AgentState


def build_agent_workflow() -> Any:
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("tool_decision", tool_decision_node)
    graph.add_node("execute_tool", execute_tool_node)
    graph.add_node("generate", generate_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "tool_decision")
    graph.add_conditional_edges(
        "tool_decision",
        lambda state: "execute_tool" if state["pending_tool"] is not None else END,
        {"execute_tool": "execute_tool", END: END},
    )
    graph.add_edge("execute_tool", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


_agent_workflow = build_agent_workflow()


def run_agent(
    query: str,
    top_k: int = 5,
    include_graph: bool = True,
    tenant_id: str = "default",
) -> AgentState:
    initial_state: AgentState = {
        "query": query,
        "top_k": top_k,
        "include_graph": include_graph,
        "tenant_id": tenant_id,
        "results": [],
        "contexts": [],
        "answer": "",
        "citations": [],
        "needs_review": False,
        "pending_tool": None,
        "tool_calls_used": 0,
    }
    return _agent_workflow.invoke(
        initial_state,
        config={"recursion_limit": 8},
    )