"""LangGraph node functions for SignalScout.

Each node receives the full SignalScoutState and returns a dict of only the
fields it produces; LangGraph merges that into the running state. ingest_node
and analysis_node call the real pipeline; brief_node and eval_node are
placeholders for Phase 6 (brief generation) and Phase 7 (RAGAS evaluation).
Every node prints what it is doing so graph execution is visible.
"""

from pathlib import Path

from src.agents.brief_generator import generate_brief
from src.agents.state import SignalScoutState
from src.evals.citation_metrics import compute_offline_scores
from src.pipeline.edgar_client import (
    download_filing_for,
    find_recent_filings,
    get_submissions,
    ticker_to_cik,
)
from src.pipeline.text_extractor import (
    PROCESSED_DATA_DIR,
    clean_filing,
    save_processed_text,
)
from src.pipeline.vector_store import create_collection, index_filing


def ingest_node(state: SignalScoutState):
    """Resolve the CIK and download the target 8-K filing.

    Why: the graph's entry point; it turns the ticker/date inputs into a CIK
    and a raw filing on disk for the rest of the pipeline to process.
    """
    ticker = state["ticker"]
    filing_date = state["filing_date"]
    print(f"[IngestNode] Resolving CIK + downloading 8-K for {ticker} ({filing_date})...")

    cik = ticker_to_cik(ticker)
    submissions = get_submissions(cik)
    filings = find_recent_filings(submissions, form_type="8-K", limit=10)
    if not filings:
        raise ValueError(f"No 8-K filings found for {ticker}")

    matches = [f for f in filings if f["filing_date"] == filing_date]
    if matches:
        filing = matches[0]
    else:
        filing = filings[0]
        print(
            f"[IngestNode] No 8-K dated {filing_date}; using most recent "
            f"({filing['filing_date']})."
        )

    raw_file_path = str(download_filing_for(cik, filing, ticker))
    print(f"[IngestNode] cik={cik}, raw_file_path={raw_file_path}")
    return {"cik": cik, "raw_file_path": raw_file_path}


def analysis_node(state: SignalScoutState):
    """Clean, chunk, and index the downloaded filing into Qdrant.

    Why: converts raw filing HTML into clean text and a set of embedded,
    NLP-scored chunks in the vector store, ready for retrieval by the brief.
    """
    raw_file_path = state["raw_file_path"]
    ticker = state["ticker"]
    filing_date = state["filing_date"]
    collection_name = state["collection_name"]
    print(f"[AnalysisNode] Cleaning + chunking + indexing {raw_file_path}...")

    text = clean_filing(raw_file_path)
    processed_file_path = PROCESSED_DATA_DIR / (Path(raw_file_path).stem + ".txt")
    save_processed_text(text, processed_file_path)

    create_collection(collection_name)
    chunk_count = index_filing(
        collection_name, processed_file_path, ticker=ticker, filing_date=filing_date
    )

    print(f"[AnalysisNode] processed_file_path={processed_file_path}, chunk_count={chunk_count}")
    return {
        "processed_file_path": str(processed_file_path),
        "chunk_count": chunk_count,
    }


def brief_node(state: SignalScoutState):
    """Generate the structured, citation-backed intelligence brief.

    Why: retrieves the filing's chunks and has Claude write a cited brief
    grounded in them; the retrieved chunks are passed through to the eval node
    so Phase 7 can score the brief against the context it was built from.
    """
    ticker = state["ticker"]
    filing_date = state["filing_date"]
    collection_name = state["collection_name"]
    print(f"[BriefNode] Generating brief for {ticker} ({filing_date})...")

    brief, retrieved_chunks = generate_brief(ticker, filing_date, collection_name)
    print(
        f"[BriefNode] brief grounded in {len(retrieved_chunks)} chunks "
        f"via {brief['model']}."
    )
    return {"brief": brief, "retrieved_chunks": retrieved_chunks}


def _fmt_score(score):
    """Format a score for logging: two decimals, or "n/a" when None.

    Why: None means "not computed", and printing it as n/a keeps it from being
    read as a zero.
    """
    return "n/a" if score is None else f"{score:.2f}"


def eval_node(state: SignalScoutState):
    """Score the brief with offline citation metrics.

    Computes the citation resolution rate (citation_validity) and
    citation_coverage from the brief and the chunks it was grounded in.
    faithfulness and relevance stay None until the RAGAS step is added.

    Why: every run gets a cheap, deterministic grounding check now, without
    zeroed placeholders that look like real failing scores.
    """
    print("[EvalNode] Scoring brief (offline citation metrics)...")
    eval_scores = compute_offline_scores(state["brief"], state["retrieved_chunks"])
    print(
        "[EvalNode] citation resolution rate="
        f"{_fmt_score(eval_scores['citation_validity'])}, "
        f"citation coverage={_fmt_score(eval_scores['citation_coverage'])}"
    )
    return {"eval_scores": eval_scores}
