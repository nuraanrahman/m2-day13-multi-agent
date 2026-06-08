"""
graph.py — compile the multi-agent StateGraph.

Flow:
  supervisor → route_to_specialists (Send API)
             → tech_agent  ──┐
             → domain_agent ─┤  (parallel, only whichever were selected)
                             └→ synthesizer → END
"""
from langgraph.graph import StateGraph, END
from langgraph.types import Send

from state import MultiAgentState
from nodes import supervisor_node, tech_agent, domain_agent, synthesizer_node


def route_to_specialists(state: MultiAgentState) -> list[Send]:
    """Fan out to whichever specialists the supervisor selected, in parallel."""
    return [
        Send(agent, {"question": state["question"]})
        for agent in state["agents_to_call"]
    ]


def build_graph():
    builder = StateGraph(MultiAgentState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("tech_agent", tech_agent)
    builder.add_node("domain_agent", domain_agent)
    builder.add_node("synthesizer", synthesizer_node)

    builder.set_entry_point("supervisor")

    # Send API: supervisor fans out to selected specialists in parallel
    builder.add_conditional_edges(
        "supervisor",
        route_to_specialists,
        ["tech_agent", "domain_agent"],
    )

    # Both specialists converge on synthesizer (LangGraph fans in automatically)
    builder.add_edge("tech_agent", "synthesizer")
    builder.add_edge("domain_agent", "synthesizer")
    builder.add_edge("synthesizer", END)

    return builder.compile()


graph = build_graph()
