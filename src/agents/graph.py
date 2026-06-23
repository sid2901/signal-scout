"""LangGraph assembly for SignalScout.

Wires the four nodes into a fixed linear pipeline and exposes run_pipeline() as
the single entry point for executing it end to end.
"""

from langgraph.graph import END, START, StateGraph

from src.agents.nodes import analysis_node, brief_node, eval_node, ingest_node
from src.agents.state import SignalScoutState


def build_graph():
    """Build and compile the SignalScout pipeline graph.

    Why: wires the four nodes into a fixed sequence (ingest -> analysis ->
    brief -> eval) and compiles it into a runnable app.
    """
    builder = StateGraph(SignalScoutState)
    builder.add_node("ingest", ingest_node)
    builder.add_node("analysis", analysis_node)
    builder.add_node("brief", brief_node)
    builder.add_node("eval", eval_node)

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "analysis")
    builder.add_edge("analysis", "brief")
    builder.add_edge("brief", "eval")
    builder.add_edge("eval", END)

    return builder.compile()


def run_pipeline(ticker, filing_date, collection_name):
    """Run the full pipeline for one filing and return the final state.

    Why: single entry point that seeds the graph with the three required
    inputs, invokes it, and returns the fully populated state.
    """
    app = build_graph()
    initial_state = {
        "ticker": ticker,
        "filing_date": filing_date,
        "collection_name": collection_name,
    }
    return app.invoke(initial_state)
