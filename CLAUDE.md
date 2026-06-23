# SignalScout — Automated Earnings Intelligence Agent

## Purpose

A multi-agent pipeline that ingests SEC EDGAR earnings filings, runs HuggingFace
NLP analysis, generates structured intelligence briefs with citations, and
evaluates every brief with RAGAS scores.

## Tech Stack

- **Orchestration:** LangGraph
- **LLMs:** Claude 3.5 Sonnet (primary), GPT-4o mini (fallback)
- **HuggingFace models:**
  - `ProsusAI/finbert` — financial sentiment
  - `facebook/bart-large-mnli` — zero-shot classification
  - `sentence-transformers/all-MiniLM-L6-v2` — embeddings
- **Vector DB:** Qdrant
- **Relational DB:** PostgreSQL
- **Task queue:** Celery + Redis
- **Evals:** RAGAS + LangSmith
- **API:** FastAPI
- **Frontend:** React

## Folder Structure

- `src/agents/` — LangGraph agent nodes
- `src/pipeline/` — ingest and HuggingFace processing
- `src/evals/` — RAGAS eval harness
- `data/raw/` — downloaded EDGAR filings (HTML)
- `data/processed/` — cleaned text files

## Project Phase

- **Current phase:** Phase 5 — LangGraph agent orchestration
- **Next phase:** Phase 6 — Brief generation

## Phase 2 outputs

- **`data/raw/`** — raw HTML of the EX-99.1 earnings press release exhibit.
  Falls back to the 8-K cover document if no EX-99.1 is found. Named
  `{TICKER}_{filing_date}_{accession}.html`.
- **`data/processed/`** — cleaned UTF-8 plain text, iXBRL stripped. Same
  basename as the raw file with a `.txt` extension. Ready for NLP consumption.
- **Resolved in Phase 3:** the SEC viewer's document-header table (e.g.
  `EX-99.1 / 2 / Document / Exhibit 99.1`) that used to lead some processed
  files is now stripped by `trim_header()` in the `clean_filing()` pipeline.

## Phase 3 outputs

- **`process_filing(text_path)`** returns a list of dicts, one per paragraph,
  each with keys: `text`, `sentiment`, `risk`, `embedding`.
- **Sentiment labels:** `positive` / `neutral` / `negative` (FinBERT,
  `ProsusAI/finbert`). Each is `{label, score}`.
- **Risk categories:** `revenue growth`, `macro risk`, `supply chain`,
  `competition`, `regulatory`, `guidance` (BART zero-shot,
  `facebook/bart-large-mnli`). Each is `{label, score}` for the top category.
- **Embedding dimensions:** 384 floats (`sentence-transformers/all-MiniLM-L6-v2`).
- **Known limitation:** the single-`\n` split produces 400+ "paragraphs" per
  filing, including table rows and short fragments. Phase 4 chunking replaces
  this with ~500-token coherent chunks before embedding.

## Phase 4 outputs

- **Qdrant** runs locally via Docker (container `signalscout-qdrant`) at
  `localhost:6333`, persisting to `./qdrant_storage`.
- **Collection `earnings`:** 384-dim vectors, cosine distance. Created via
  `create_collection(name, vector_size=384)` (create-if-missing, never wipes).
- **Chunking:** `chunker.py` splits cleaned text into ~230-token windows
  (50-token overlap) — sized under MiniLM's 256 WordPiece limit. ~16 chunks per
  filing vs. the 400+ naive paragraphs.
- **Point payload schema:** `text`, `sentiment_label`, `sentiment_score`,
  `risk_label`, `risk_score`, `source_file`, `ticker`, `filing_date`,
  `chunk_index`.
- **Point IDs:** collision-safe 64-bit hash of `ticker + filing_date +
  chunk_index` (md5, first 16 hex chars), so chunks from different filings
  coexist without overwriting.
- **Entry point:** `index_filing(collection_name, text_path, ticker,
  filing_date)` chunks a processed `.txt` and inserts all its chunks.
  `search(collection_name, query, top_k)` returns ranked hits with
  `{score, text, ticker, filing_date, sentiment_label, risk_label}`.

## Phase 5 outputs

- **`SignalScoutState`** (`src/agents/state.py`): the LangGraph state TypedDict.
  - Inputs (required): `ticker`, `filing_date`, `collection_name`.
  - Produced (`NotRequired`): `cik`, `raw_file_path` (IngestNode);
    `processed_file_path`, `chunk_count` (AnalysisNode); `brief`,
    `retrieved_chunks` (BriefNode); `eval_scores` (EvalNode). `eval_scores` is
    an `EvalScores` TypedDict: `faithfulness`, `relevance`, `citation_recall`.
- **Nodes** (`src/agents/nodes.py`), each returns only the fields it produces:
  - `ingest_node` — resolve CIK, select the 8-K matching `filing_date` (else
    most recent, with a warning), download exactly one filing.
  - `analysis_node` — clean → chunk → `create_collection` (if missing) →
    `index_filing`; produces `processed_file_path` + `chunk_count`.
  - `brief_node` — **stub pending Phase 6**: placeholder brief, empty
    `retrieved_chunks`.
  - `eval_node` — **stub pending Phase 7**: zeroed RAGAS scores.
- **Graph** (`src/agents/graph.py`): fixed linear sequence
  `ingest → analysis → brief → eval`. Entry point
  `run_pipeline(ticker, filing_date, collection_name)` seeds the three inputs,
  invokes the compiled graph, and returns the fully populated final state.

## Rules

- Always activate the venv before running Python.
- Use `python-dotenv` for all environment variables.
- Never hardcode API keys.
- Add a docstring to every function explaining **what** it does and **why**.
- Keep functions small — one job per function.
- macOS environment.
