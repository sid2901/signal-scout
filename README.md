# SignalScout

SignalScout turns an SEC earnings filing into a short brief where each claim is
cited. You give it a ticker and a filing date. It downloads the company's 8-K
earnings press release (the EX-99.1 exhibit) from SEC EDGAR, cleans it and
splits it into chunks, and tags each chunk with financial sentiment (FinBERT)
and a risk theme (BART zero-shot). The chunks go into a Qdrant vector store.
Claude then writes a structured brief from the chunks retrieved for that
filing, citing each key finding and risk with `[n]` markers. The pipeline
checks those citations against the retrieved chunks and scores them offline.
A Streamlit app shows the brief with its sources.

## Pipeline

```
 ticker, filing_date
        │
        ▼
 ┌──────────────┐   ┌──────────────────┐   ┌──────────────┐   ┌──────────────┐
 │   ingest     │──►│    analysis      │──►│    brief     │──►│     eval     │
 └──────────────┘   └──────────────────┘   └──────────────┘   └──────────────┘
   SEC EDGAR:         clean HTML →          6 topic queries     citation
   ticker → CIK,      ~230-token chunks →   scoped to this      resolution rate
   pick the 8-K,      FinBERT sentiment,    filing → numbered   and coverage
   download           BART risk theme,      excerpts → Claude   (offline, no LLM)
   EX-99.1            MiniLM embeddings     (structured JSON)
                      → Qdrant              → validate [n]
                                              citations, style
                                              lint
        │                   │                     │                   │
        ▼                   ▼                     ▼                   ▼
   data/raw/*.html    data/processed/*.txt   brief + sources     eval_scores
                      Qdrant "earnings"

                    Streamlit app (app.py): shows a brief, its scores,
                    citation sources, and warnings
```

The four steps are LangGraph nodes in a fixed linear graph
(`src/agents/graph.py`, entry point `run_pipeline`).

## How to run

Requires Python 3.13 (that's what it was developed on), Docker, and macOS or
Linux.

```bash
# 1. Virtual environment and dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Qdrant (local, persists to ./qdrant_storage)
docker run -d --name signalscout-qdrant \
  -p 6333:6333 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant

# 3. .env in the project root (git-ignored; see keys below)

# 4. The app
streamlit run app.py

# 5. Tests (offline: no Docker, network, models, or API key needed)
python -m pytest -q
```

`.env` keys:

```
SEC_USER_AGENT=SignalScout your-name@example.com   # SEC EDGAR requires a contact User-Agent
ANTHROPIC_API_KEY=...                               # live briefs only
BRIEF_MODEL=claude-sonnet-4-6                       # optional; this is the default
```

The app opens in **fixture mode** and shows `examples/aapl_brief.json`. This
mode needs no Qdrant, models, or API key. **Live mode** is a sidebar toggle
that runs the full pipeline. It needs Qdrant running and an
`ANTHROPIC_API_KEY` with credits, and it is disabled when the key is unset or
empty. The app only checks that the key is present and never displays it.

To run the pipeline without the app:

```bash
python -c "from src.agents.graph import run_pipeline; \
print(run_pipeline('AAPL', '2026-04-30', 'earnings')['brief']['headline'])"
```

## Review

`examples/aapl_brief.json` is a live `claude-sonnet-4-6` run for AAPL's
2026-04-30 filing. Its claims were checked by hand against the cited excerpts
before it was saved. Its sources are the retrieved chunks, verbatim from
`data/processed/`. (`examples/sample_with_warnings.json` is a separate,
hand-written sample, used to test how the app shows warnings. It is not model
output.)

Each claim was marked **supported**, **partial**, or **unsupported** against
its cited excerpts. The results below cover one filing and one run per
prompt version, scored by the author:

| Prompt version | Supported | Partial | Unsupported | Claims |
|----------------|----------:|--------:|------------:|-------:|
| v1             | 8         | 6       | 0           | 14     |
| v2             | 15        | 1       | 0           | 16     |
| v3             | 19        | 1       | 0           | 20     |

The rubric was written after seeing v1's failures, so it is not an independent
measure. These are three single runs on one filing, not a benchmark.

## Limitations

- **Citation resolution rate and coverage measure format, not accuracy.** They
  check that each `[n]` points to a retrieved excerpt and that each claim
  cites at least one. They do not check that the excerpt supports the claim.
- **`summary` and `sentiment_overview` are uncited.** Only key findings and
  risks carry citations.
- **Most risks restate the forward-looking-statements boilerplate** in the
  press release, not risks specific to the quarter.
- **Interpretive wording is reduced, not eliminated.** A later, unreviewed live
  run put "driven by" back into the headline. The prompt tells the model not to
  add causes or characterizations that no excerpt uses. The style lint flags
  phrases like this in `style_warnings` for review, but it does not remove
  them.
- **Faithfulness and relevance (RAGAS) are not built** and show as `n/a`.
- **PostgreSQL, FastAPI, Celery, and deployment are not built.**

## Project layout

```
app.py                  Streamlit viewer
src/pipeline/           EDGAR client, HTML cleaner, NLP models, chunker, Qdrant
src/agents/             LangGraph state, nodes, graph, brief generator
src/evals/              offline citation metrics
examples/               reviewed brief fixture
tests/                  pytest suite (offline)
```

## AI assistance

This project was built with AI assistance (Claude Code). The design decisions,
the review of the example brief, and the scoring in the results table are the
author's.

### The viewer

The Streamlit app organizes a brief into tabs: **Overview** (summary and
scores), **Key findings**, **Risks**, **Sentiment**, and **Warnings**.
In Key findings and Risks, each claim sits in its own card with a row of
citation pills. Picking a pill shows the cited excerpt in a source panel
beside the claims, with a "Supporting:" line naming the claim it backs.
The panel stays in view while you scroll. Scores that aren't built yet
(faithfulness, relevance) read "Not computed" rather than zero.