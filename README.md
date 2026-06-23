# SignalScout — Automated Earnings Intelligence Agent

SignalScout is a multi-agent pipeline that turns raw SEC earnings filings into
structured, cited intelligence briefs. Given a ticker and a filing date, it
downloads the company's 8-K earnings press release from SEC EDGAR, cleans it,
splits it into embedding-sized chunks, scores each chunk for financial
sentiment (FinBERT) and risk theme (BART zero-shot), and stores everything in a
Qdrant vector database. A LangGraph agent then retrieves the most relevant
chunks for a query, generates a structured brief with an LLM, and evaluates that
brief with RAGAS metrics — so every output ships with a measurable quality
score, not just vibes.

> **Build status:** Phases 1–5 are implemented, tested (24 passing tests), and
> validated live on real Apple earnings data. The ingest → analysis → retrieval
> path is fully working. `brief_node` (LLM generation) and `eval_node` (RAGAS)
> are wired into the graph as stubs and are the subject of Phases 6–7.

---

## Architecture

```
 INPUTS                          LangGraph StateGraph  (run_pipeline)
 ticker
 filing_date  ───────────►  ingest ──► analysis ──► brief ──► eval ──► final state
 collection_name             │           │           │         │
                             ▼           ▼           ▼         ▼
 ┌─────────────┐   ┌──────────────┐  ┌─────────┐  ┌──────────────┐
 │  SEC EDGAR  │   │ HuggingFace  │  │ Qdrant  │  │  LLM + RAGAS │
 │  (filings)  │   │   models     │  │ vectors │  │  (Phase 6/7) │
 └─────────────┘   └──────────────┘  └─────────┘  └──────────────┘

 ingest_node    : ticker -> CIK, find the 8-K for filing_date, download EX-99.1
                  exhibit (the earnings press release).            -> raw_file_path, cik
 analysis_node  : clean HTML (strip iXBRL + header) -> token-chunk (~230 tok,
                  50 overlap) -> sentiment + risk + embed -> upsert to Qdrant.
                                                              -> processed_file_path, chunk_count
 brief_node     : [Phase 6] semantic search -> Claude writes a cited brief.
                                                              -> brief, retrieved_chunks
 eval_node      : [Phase 7] RAGAS scores the brief.           -> eval_scores
```

Data flow on disk: `data/raw/*.html` (downloaded exhibit) →
`data/processed/*.txt` (cleaned text) → Qdrant collection `earnings`
(384-dim vectors + sentiment/risk/source payload).

---

## Tech stack

| Layer | Choice | Why |
|-------|--------|-----|
| Orchestration | **LangGraph** | Typed state machine for multi-step agents; explicit nodes/edges make the pipeline inspectable and each step independently testable. |
| LLMs | **Claude 3.5 Sonnet** (primary), **GPT-4o mini** (fallback) | Sonnet for high-quality structured reasoning over filings; a cheaper fallback for resilience and cost control. |
| Sentiment | **ProsusAI/finbert** | Tuned on financial text — reads earnings language far better than a general sentiment model. |
| Risk tagging | **facebook/bart-large-mnli** | Zero-shot classification scores arbitrary risk categories with no custom training. |
| Embeddings | **sentence-transformers/all-MiniLM-L6-v2** | Compact, fast 384-dim vectors that run locally on Apple Silicon (MPS). |
| Vector DB | **Qdrant** | Local Docker deploy, cosine search, rich metadata payloads stored alongside vectors. |
| Tokenization | **tiktoken** | Accurate token counting so chunks stay under the embedder's real token limit. |
| Evals | **RAGAS + LangSmith** | Faithfulness / relevance / citation-recall scoring + tracing, so quality is measured, not assumed. |
| Relational DB | **PostgreSQL** *(planned)* | Durable store for briefs and run history. |
| Task queue | **Celery + Redis** *(planned)* | Background/scheduled ingestion at scale. |
| API / UI | **FastAPI + React** *(planned)* | Serve and browse briefs. |
| Tests | **pytest** | Offline, mock-based contract tests across every module. |

---

## Running it locally

Prerequisites: **Python 3.9+** (developed on 3.13), **Docker** (for Qdrant), macOS/Linux.

```bash
# 1. Clone and enter the project
cd signalscout

# 2. Create and activate the virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
#    Create a .env file (see keys below) and fill in real values.
#    SEC requires a descriptive User-Agent; the LLM keys are needed for Phase 6.

# 5. Start Qdrant (persists to ./qdrant_storage)
docker run -d --name signalscout-qdrant \
  -p 6333:6333 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant

# 6. Run the pipeline
python -c "from src.agents.graph import run_pipeline; \
print(run_pipeline('AAPL', '2026-04-30', 'earnings'))"

# 7. Run the tests (offline — no Docker or network needed)
python -m pytest -v
```

### Required `.env` keys

```
SEC_USER_AGENT=SignalScout your-name@email.com   # required by SEC EDGAR
ANTHROPIC_API_KEY=...                             # Phase 6 (Claude)
OPENAI_API_KEY=...                                # Phase 6 (GPT-4o mini fallback)
ALPHA_VANTAGE_KEY=...
LANGSMITH_API_KEY=...                             # Phase 7 (evals/tracing)
LANGCHAIN_TRACING_V2=false                        # set true once a real LangSmith key exists
LANGCHAIN_PROJECT=signal-scout
```

> All secrets live in `.env` (git-ignored). Nothing is hardcoded.

---

## What each phase built

| Phase | Scope | Key modules |
|-------|-------|-------------|
| **1 — Environment** | venv, folder structure, base deps, project rules | — |
| **2 — Ingest** | SEC EDGAR client (ticker→CIK, single-chokepoint rate-limited fetch, EX-99.1 exhibit selection with cover fallback) + HTML→text cleaner (iXBRL stripping, header trimming) | `src/pipeline/edgar_client.py`, `text_extractor.py` |
| **3 — NLP** | FinBERT sentiment, BART zero-shot risk, MiniLM embeddings; MPS device detection; lazy singleton model loading; per-paragraph `process_filing` | `src/pipeline/nlp_processor.py` |
| **4 — RAG + Qdrant** | tiktoken token-windowed chunker (~230 tok / 50 overlap, sized under MiniLM's 256-token cap) + Qdrant store (create-if-missing, collision-safe point IDs, embed+score+upsert, semantic search) | `src/pipeline/chunker.py`, `vector_store.py` |
| **5 — Orchestration** | LangGraph `SignalScoutState` (typed, `NotRequired` produced fields), four nodes, compiled linear graph, `run_pipeline` entry point | `src/agents/state.py`, `nodes.py`, `graph.py` |
| **6 — Brief generation** *(next)* | `brief_node`: retrieve → Claude writes a structured, cited brief | — |
| **7 — Evaluation** *(next)* | `eval_node`: RAGAS faithfulness / relevance / citation-recall | — |

---

## Portfolio value — AI engineering patterns demonstrated

- **Agent orchestration as a typed state machine** — LangGraph with a
  `TypedDict` state, `NotRequired` fields that appear only after their node
  runs, and nodes that return partial updates merged into shared state.
- **Production-grade RAG** — token-aware chunking deliberately matched to the
  *embedder's* real token limit (not a round number), overlap to preserve
  cross-boundary context, and a vector store where NLP signals travel in the
  payload so retrieval can filter and cite without re-running models.
- **Domain-specific NLP** — finance-tuned FinBERT and zero-shot BART instead of
  generic models, with results validated on real earnings language.
- **Hardware-aware inference** — automatic MPS (Apple Silicon GPU) detection
  with CPU fallback, and lazy singleton model loading to avoid reloading
  hundreds of MB per call.
- **Defensive integration with messy real-world data** — SEC rate limiting
  routed through a single network chokepoint, EX-99.1 exhibit detection by
  filename (after discovering the API's `type` field is an icon name), iXBRL
  tag stripping, and document-header trimming.
- **Resilience & cost strategy** — primary/fallback LLM design (Claude →
  GPT-4o mini) and idempotent, collision-safe vector IDs.
- **Evaluation-driven development** — every brief is scored with RAGAS, so
  output quality is a measurable number, not an assumption.
- **Test discipline** — 24 fast, fully offline tests that mock external systems
  (SEC, Qdrant, models, the LLM) and assert behavioral *contracts* (return
  shapes, key sets, token bounds, overlap), separating contract tests from the
  live checks that validate real model behavior.
```
