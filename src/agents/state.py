"""LangGraph state definitions for SignalScout.

The three inputs are required; every field a node produces is NotRequired,
because it does not exist in the state until that node has run.
"""

from typing import Any, NotRequired, TypedDict


class EvalScores(TypedDict):
    """Scores attached to a brief by EvalNode.

    A None score means "not computed" (e.g. RAGAS hasn't run, or the metric is
    undefined for this brief), never "scored zero".
    """

    faithfulness: float | None  # RAGAS; None until the RAGAS step exists
    relevance: float | None  # RAGAS; None until the RAGAS step exists
    citation_validity: float | None  # citation resolution rate (offline)
    citation_coverage: float | None  # share of claims with a valid citation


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
