"""Tests for src/agents — node functions and the compiled graph.

All pipeline I/O (SEC, disk, Qdrant, models) is monkeypatched so these run
offline. The node tests patch the pipeline functions each node calls; the
run_pipeline test patches the four node functions themselves (where graph.py
looks them up) so the graph runs without touching the real pipeline.
"""

from src.agents import graph, nodes

REQUIRED_STATE_KEYS = {
    "ticker",
    "filing_date",
    "collection_name",
    "cik",
    "raw_file_path",
    "processed_file_path",
    "chunk_count",
    "brief",
    "retrieved_chunks",
    "eval_scores",
}


def test_ingest_node_returns_cik_and_raw_file_path(monkeypatch):
    """ingest_node produces exactly cik and raw_file_path.

    Why: these are the two fields downstream nodes read from state, so the
    output contract must hold without performing any real SEC I/O.
    """
    monkeypatch.setattr(nodes, "ticker_to_cik", lambda ticker: "0000320193")
    monkeypatch.setattr(nodes, "get_submissions", lambda cik: {})
    monkeypatch.setattr(
        nodes,
        "find_recent_filings",
        lambda submissions, form_type="8-K", limit=10: [
            {
                "accession_number": "0000320193-26-000011",
                "filing_date": "2026-04-30",
                "form": "8-K",
                "primary_document": "doc.htm",
            }
        ],
    )
    monkeypatch.setattr(
        nodes,
        "download_filing_for",
        lambda cik, filing, ticker: "data/raw/AAPL_2026-04-30_x.html",
    )

    state = {
        "ticker": "AAPL",
        "filing_date": "2026-04-30",
        "collection_name": "earnings",
    }
    result = nodes.ingest_node(state)

    assert set(result) == {"cik", "raw_file_path"}


def test_analysis_node_returns_processed_path_and_chunk_count(monkeypatch):
    """analysis_node produces exactly processed_file_path and chunk_count.

    Why: BriefNode depends on the processed path being recorded and the chunk
    count reflecting what was indexed, with no real disk/Qdrant/model work.
    """
    monkeypatch.setattr(nodes, "clean_filing", lambda path: "cleaned text")
    monkeypatch.setattr(nodes, "save_processed_text", lambda text, dest: dest)
    monkeypatch.setattr(nodes, "create_collection", lambda name: True)
    monkeypatch.setattr(
        nodes,
        "index_filing",
        lambda collection, path, ticker=None, filing_date=None: 16,
    )

    state = {
        "ticker": "AAPL",
        "filing_date": "2026-04-30",
        "collection_name": "earnings",
        "raw_file_path": "/tmp/AAPL_2026-04-30_x.html",
    }
    result = nodes.analysis_node(state)

    assert set(result) == {"processed_file_path", "chunk_count"}


def test_brief_node_returns_brief_and_retrieved_chunks(monkeypatch):
    """brief_node produces exactly brief and retrieved_chunks.

    Why: EvalNode reads both keys from state, so the contract must hold; the
    generator is patched so no Qdrant or Anthropic call is made.
    """
    monkeypatch.setattr(
        nodes,
        "generate_brief",
        lambda ticker, filing_date, collection_name: (
            {"model": "test-model", "summary": "x"},
            [{"citation_id": 1, "text": "chunk"}],
        ),
    )
    state = {
        "ticker": "AAPL",
        "filing_date": "2026-04-30",
        "collection_name": "earnings",
    }
    result = nodes.brief_node(state)

    assert set(result) == {"brief", "retrieved_chunks"}
    assert len(result["retrieved_chunks"]) == 1


def test_eval_node_returns_eval_scores():
    """eval_node produces exactly eval_scores with the four EvalScores keys.

    Why: the final node must always emit a well-formed eval_scores so the
    completed state is usable by consumers.
    """
    state = {
        "ticker": "AAPL",
        "filing_date": "2026-04-30",
        "collection_name": "earnings",
        "brief": {
            "key_findings": [{"text": "Revenue grew [1].", "citations": [1]}],
            "risks": [],
            "citation_warnings": [],
        },
        "retrieved_chunks": [{"citation_id": 1, "text": "chunk"}],
    }
    result = nodes.eval_node(state)

    assert set(result) == {"eval_scores"}
    assert set(result["eval_scores"]) == {
        "faithfulness",
        "relevance",
        "citation_validity",
        "citation_coverage",
    }


def test_run_pipeline_returns_full_state(monkeypatch):
    """run_pipeline returns a state containing every required key.

    Why: the four nodes are patched (at graph's lookup point) to emit only
    their output keys, so this verifies the graph wires inputs + all node
    outputs into one fully populated final state.
    """
    monkeypatch.setattr(
        graph, "ingest_node", lambda state: {"cik": "0000320193", "raw_file_path": "r.html"}
    )
    monkeypatch.setattr(
        graph,
        "analysis_node",
        lambda state: {"processed_file_path": "p.txt", "chunk_count": 16},
    )
    monkeypatch.setattr(
        graph,
        "brief_node",
        lambda state: {"brief": {"summary": "x"}, "retrieved_chunks": []},
    )
    monkeypatch.setattr(
        graph,
        "eval_node",
        lambda state: {
            "eval_scores": {
                "faithfulness": None,
                "relevance": None,
                "citation_validity": 1.0,
                "citation_coverage": 1.0,
            }
        },
    )

    final = graph.run_pipeline("AAPL", "2026-04-30", "earnings")

    assert REQUIRED_STATE_KEYS <= set(final)
