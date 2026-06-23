"""LangGraph state definitions for SignalScout.

The three inputs are required; every field a node produces is NotRequired,
because it does not exist in the state until that node has run.
"""

from typing import Any, NotRequired, TypedDict


class EvalScores(TypedDict):
    """RAGAS-style scores attached to a brief by EvalNode."""

    faithfulness: float
    relevance: float
    citation_recall: float


class SignalScoutState(TypedDict):
    """State passed between the four pipeline nodes."""

    # --- Inputs (required, set before the graph runs) ---
    ticker: str
    filing_date: str
    collection_name: str

    # --- IngestNode outputs ---
    cik: NotRequired[str]
    raw_file_path: NotRequired[str]

    # --- AnalysisNode outputs ---
    processed_file_path: NotRequired[str]
    chunk_count: NotRequired[int]

    # --- BriefNode outputs ---
    brief: NotRequired[dict[str, Any]]
    retrieved_chunks: NotRequired[list[dict[str, Any]]]

    # --- EvalNode outputs ---
    eval_scores: NotRequired[EvalScores]
