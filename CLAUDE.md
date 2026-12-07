# SignalScout — Automated Earnings Intelligence Agent

## Purpose

A multi-agent pipeline that ingests SEC EDGAR earnings filings, runs HuggingFace
NLP analysis, generates structured intelligence briefs with citations, and
evaluates every brief with RAGAS scores.

## Tech Stack

- **Orchestration:** LangGraph
- **LLMs:** Claude Sonnet 4.6 (primary; `BRIEF_MODEL` env var, default
  `claude-sonnet-4-6`), GPT-4o mini (fallback)
- **HuggingFace models:**
  - `ProsusAI/finbert` — financial sentiment
  - `facebook/bart-large-mnli` — zero-shot classification
  - `sentence-transformers/all-MiniLM-L6-v2` — embeddings
- **Vector DB:** Qdrant
- **Relational DB:** PostgreSQL
- **Task queue:** Celery + Redis
- **Evals:** RAGAS + LangSmith
- **API:** FastAPI
- **Frontend:** Streamlit (local; React only if a hosted version is built later)

## Folder Structure

- `src/agents/` — LangGraph agent nodes
- `src/pipeline/` — ingest and HuggingFace processing
- `src/evals/` — RAGAS eval harness
- `data/raw/` — downloaded EDGAR filings (HTML)
- `data/processed/` — cleaned text files

## Project Phase

- **Current phase:** Phase 7 part 1 done (offline citation eval); live LLM
  call and RAGAS pending API credits
- **Next phase:** inline [n] marker fix, Streamlit app, then RAGAS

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
    an `EvalScores` TypedDict: `faithfulness`, `relevance`, `citation_validity`,
    `citation_coverage` (all `float | None`; see Phase 7 part 1).
- **Nodes** (`src/agents/nodes.py`), each returns only the fields it produces:
  - `ingest_node` — resolve CIK, select the 8-K matching `filing_date` (else
    most recent, with a warning), download exactly one filing.
  - `analysis_node` — clean → chunk → `create_collection` (if missing) →
    `index_filing`; produces `processed_file_path` + `chunk_count`.
  - `brief_node` — calls `generate_brief` (Phase 6); produces `brief` +
    `retrieved_chunks`.
  - `eval_node` — offline citation metrics (Phase 7 part 1); RAGAS fields
    stay `None` until the RAGAS step lands.
- **Graph** (`src/agents/graph.py`): fixed linear sequence
  `ingest → analysis → brief → eval`. Entry point
  `run_pipeline(ticker, filing_date, collection_name)` seeds the three inputs,
  invokes the compiled graph, and returns the fully populated final state.

## Phase 6 outputs

- **`generate_brief(ticker, filing_date, collection_name)`**
  (`src/agents/brief_generator.py`) is the Phase 6 entry point. It returns
  `(brief, retrieved_chunks)`; `brief_node` now calls it instead of returning a
  stub.
- **Retrieval:** `retrieve_chunks()` runs six topic queries (revenue, guidance,
  margins, risks, capital return, segments) via `search()` **scoped to the
  target filing** (`ticker` + `filing_date`), dedupes by `chunk_index` keeping
  the highest-scoring hit, and numbers the survivors from 1 in document order
  (`citation_id`). `search()` gained optional `ticker`/`filing_date` filter args
  (Qdrant payload filter) and now also returns `chunk_index`.
- **Generation:** Claude writes the brief from a numbered RAG context with
  inline `[n]` citations, using structured outputs
  (`output_config.format` + `BRIEF_SCHEMA`) so the response is always
  schema-valid JSON. Model is `BRIEF_MODEL` (env var, default
  `claude-sonnet-4-6` — the CLAUDE.md "primary" Claude 3.5 Sonnet is retired;
  set `BRIEF_MODEL=claude-opus-4-8` for the Opus tier).
- **Brief shape:** `headline`, `summary`, `key_findings[]`
  (`{text, citations[]}`), `sentiment_overview`, `risks[]`
  (`{text, citations[]}`), plus appended `ticker`, `filing_date`, `model`, and
  `sources[]` (the citation map: `{id, chunk_index, text, sentiment_label,
  risk_label, score}`). Empty filings get a well-formed placeholder brief with
  no LLM call.
- **`retrieved_chunks`** (passed through state to the eval node) is the numbered
  chunk list the brief was grounded in — the contexts Phase 7's RAGAS harness
  scores against.

## Phase 7 (part 1) outputs: offline citation eval

- **`compute_offline_scores(brief, retrieved_chunks)`**
  (`src/evals/citation_metrics.py`) is what `eval_node` calls. It needs no LLM
  and no network, and returns `EvalScores`.
- **Citation resolution rate** (field `citation_validity`): valid citations ÷
  all citations originally made. "Valid" means the id is a `citation_id` in
  `retrieved_chunks`. The invalid count is
  `max(ids on claims not in retrieved_chunks, ids in citation_warnings)`, so a
  validated brief (bad ids moved to warnings) and an unvalidated brief (bad ids
  still on the claims) are scored the same way.
- **Citation coverage** (field `citation_coverage`): share of `key_findings` +
  `risks` claims with at least one valid citation.
- **`None` means not computed, never zero.** `faithfulness` and `relevance` stay
  `None` until RAGAS runs. Resolution rate is `None` when the brief cites
  nothing; coverage is `None` when it has no claims (e.g. the empty-filing
  placeholder brief). Logs print `None` as `n/a`.
- **Brief-side validation** (`brief_generator.py`): after parsing, citation ids
  that aren't in the retrieved set are removed from each claim's `citations`
  list, and their inline `[n]` markers are removed from the claim `text` (valid
  markers are kept, so `[2][17]` becomes `[2]`). Both are recorded in
  `brief["citation_warnings"]` (`{section, index, invalid_citations,
  stripped_markers, unsupported}`), and claims left with no valid citation get
  `"unsupported": true`. A `max_tokens` or `refusal` stop raises
  `RuntimeError` before parsing. Tickers are uppercased.
- **Free-text fields:** invalid `[n]` markers are also removed from `headline`,
  `summary`, and `sentiment_overview` (cleaned text is `strip()`ped) and
  recorded in `brief["field_warnings"]` as `{field, stripped_markers}`. The
  list is always present and empty when clean. It doesn't feed the citation
  metrics.
- **Style lint:** the prompt forbids causes, trends, and characterizations
  that no cited excerpt uses (in every field, including headline, summary, and
  sentiment_overview), and asks for an `inference:` prefix on inferences.
  `_lint_style` scans all text fields and claims for `BANNED_PHRASES`
  ("driven by", "rebounded", "reflecting", "fueled"; whole word, any case) and
  records hits in `brief["style_warnings"]` as `{field, index, phrase}`, with
  `index` None for free-text fields. It flags but never edits text, and the
  list is always present.

## Streamlit app

- **Run:** `streamlit run app.py` from the project root, venv active.
- **Fixture mode (default):** loads `examples/aapl_brief.json`, a
  `{brief, eval_scores}` payload (the same shape a live run returns). It is a
  **reviewed live brief**: real `claude-sonnet-4-6` output for AAPL 2026-04-30
  (14 key findings, 6 risks, 12 sources), checked by hand before being saved.
  Its `sources` are the retrieved chunks, verbatim from `data/processed/`. It
  is clean: no unsupported claims, all warning lists empty, citation
  resolution rate and coverage 1.00, RAGAS fields `null`. Needs no Qdrant,
  models, or API key.
- **Live mode:** a sidebar toggle that calls `run_pipeline` (needs Qdrant and
  API credits). It is disabled when `ANTHROPIC_API_KEY` is unset or empty. The
  app only checks that the key is present, with `os.getenv`, and never shows it.
  `run_live` turns failures into fixed messages (never `str(e)`): an
  `anthropic.AuthenticationError` becomes `AUTH_ERROR_MESSAGE`; anything else
  shows only the exception type, with the traceback logged to the terminal.
  The pipeline and `anthropic` are imported inside `run_live`, so fixture mode
  stays fast.
- **UI:** `layout="wide"`, with content capped at ~1100px by `PAGE_CSS`
  (injected with `st.html`). Above the tabs: the headline (`st.subheader`),
  ticker/date/model badges, and the provenance banner from
  `provenance_caption()` (`st.warning` for sample data, `st.info` for a
  reviewed saved brief, none for live runs). Tabs: **Overview** (summary,
  then score tiles in two groups: "Citation checks" = resolution rate and
  coverage, and "Automated faithfulness (not built yet)" = faithfulness and
  relevance; `None` shows as "Not computed"; each tile has a `help`
  tooltip), **Key findings** and **Risks** (claims in bordered containers,
  each with a "Sources:" pills row, at 60% width beside a 40% source panel),
  **Sentiment**, and **Warnings (n)** (citation, field, and style warnings,
  each list read with `.get`; always present, showing "No warnings." when
  empty). Claims missing support get an orange "Unsupported" badge.
- **Source panel:** picking a pill calls `select_source`, which clears the
  other pills in that section and stores the citation id under
  `picked-<section>` and the claim's index under `picked-claim-<section>`
  (both `None` when unpicked). The panel reads them via `picked_source` and
  `picked_claim` (which returns `None` for an out-of-range index), shows
  "**Supporting:** <claim text>" above the excerpt, and puts the excerpt in a
  fixed-height (320px, `EXCERPT_HEIGHT`) scrollable box. These functions take
  an optional `state` mapping (default `st.session_state`) so they can be
  tested with a dict. The panel is sticky: `PAGE_CSS` pins its column
  (container key `source-panel-<section>`) below the top bar while the
  claims scroll.
- **Theme:** `.streamlit/config.toml` sets only `primaryColor` and
  `toolbarMode = "minimal"`; the theme base is unset, so it follows the
  user's light/dark setting.
- **Tests** (`tests/test_app.py`): helper unit tests plus Streamlit `AppTest`
  checks. AppTest runs set `ANTHROPIC_API_KEY=""` instead of deleting it,
  because `load_dotenv()` doesn't override a variable that is already set.

## Rules

- Always activate the venv before running Python.
- Use `python-dotenv` for all environment variables.
- Never hardcode API keys.
- Add a docstring to every function explaining **what** it does and **why**.
- Keep functions small — one job per function.
- macOS environment.
