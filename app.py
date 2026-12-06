"""SignalScout brief viewer (Streamlit).

Shows one intelligence brief: headline, summary, eval scores, key findings and
risks with their citations, and the source chunk text for a picked citation.
By default it loads the sample fixture in examples/aapl_brief.json; a live-mode
toggle runs the full pipeline instead, and is disabled when no API key is set.

Run from the project root with the venv active:  streamlit run app.py

Why a separate viewer: it lets a person check a brief's grounding by reading
the cited chunks, and it works offline from the fixture, without Qdrant, the
HuggingFace models, or API credits.
"""

import json
import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

FIXTURE_PATH = Path(__file__).resolve().parent / "examples" / "aapl_brief.json"

REQUIRED_TOP_KEYS = ("brief", "eval_scores")
REQUIRED_BRIEF_KEYS = (
    "headline",
    "summary",
    "key_findings",
    "risks",
    "sentiment_overview",
    "sources",
    "citation_warnings",
)

# EvalScores field -> label shown to users.
SCORE_LABELS = {
    "citation_validity": "Citation resolution rate",
    "citation_coverage": "Citation coverage",
    "faithfulness": "Faithfulness",
    "relevance": "Relevance",
}

AUTH_ERROR_MESSAGE = (
    "Authentication failed. Check that ANTHROPIC_API_KEY in .env is a valid key."
)
CREDIT_ERROR_MESSAGE = (
    "Your Anthropic API credit balance is too low. Add credits in Plans & Billing."
)
GENERIC_ERROR_MESSAGE = (
    "Live run failed ({kind}). Check that Qdrant is running "
    "(docker start signalscout-qdrant); details are in the terminal."
)


# --- Data and state ---------------------------------------------------------


@st.cache_data
def load_fixture(path):
    """Read and parse the fixture JSON at path.

    Why: fixture mode needs no pipeline at all; caching avoids re-reading the
    file on every Streamlit rerun.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def validate_payload(data):
    """Return the required keys missing from a {brief, eval_scores} payload.

    Brief keys are reported as "brief.<key>". An empty list means valid.

    Why: a malformed fixture or result should produce a clear error message,
    not a KeyError halfway through rendering.
    """
    missing = [key for key in REQUIRED_TOP_KEYS if key not in data]
    brief = data.get("brief", {})
    missing += [f"brief.{key}" for key in REQUIRED_BRIEF_KEYS if key not in brief]
    return missing


def has_api_key():
    """Return True if ANTHROPIC_API_KEY is set (non-empty).

    Why: live mode is disabled without a key. Only a bool leaves this
    function, so the key itself never reaches the UI.
    """
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _generic_error(exc):
    """Log exc with its traceback and return the generic UI message.

    Why: unexpected failures need full details for debugging, but those go
    to the terminal only; the page gets just the exception type.
    """
    logger.exception("Live pipeline run failed")
    return GENERIC_ERROR_MESSAGE.format(kind=type(exc).__name__)


def _bad_request_message(exc):
    """Map an anthropic.BadRequestError to a fixed UI message.

    Returns CREDIT_ERROR_MESSAGE when the error is about the credit balance,
    otherwise the generic message.

    Why: a low credit balance comes back as a 400, and users need to know to
    add credits rather than debug the pipeline. The error text is only
    checked here, never returned.
    """
    if "credit balance" in str(exc).lower():
        return CREDIT_ERROR_MESSAGE
    return _generic_error(exc)


def run_live(ticker, filing_date, collection_name):
    """Run the full pipeline and return (payload, error_message).

    On success payload is {"brief", "eval_scores"} and error_message is None;
    on failure payload is None and error_message is a short fixed message.

    Why: the pipeline is imported here, not at the top, so fixture mode never
    loads Qdrant or the HuggingFace models (anthropic is imported here too,
    since only live mode uses it). Errors map to fixed messages, never
    str(e), so nothing from the request can leak into the UI.
    """
    import anthropic

    from src.agents.graph import run_pipeline

    try:
        state = run_pipeline(ticker, filing_date, collection_name)
    except anthropic.AuthenticationError:
        return None, AUTH_ERROR_MESSAGE
    except anthropic.BadRequestError as exc:
        return None, _bad_request_message(exc)
    except Exception as exc:  # noqa: BLE001 — any failure becomes a UI message
        return None, _generic_error(exc)
    return {"brief": state["brief"], "eval_scores": state["eval_scores"]}, None


def format_score(score):
    """Format a score as two decimals, or "n/a" when None.

    Why: None means "not computed", and showing it as 0 would read as a bad
    score. (Same rule as nodes._fmt_score; kept here so the app doesn't
    import the heavy pipeline modules.)
    """
    return "n/a" if score is None else f"{score:.2f}"


def sources_by_id(brief):
    """Map citation id -> source entry for the brief.

    Why: picking a citation needs a quick lookup of the chunk it points at.
    """
    return {source["id"]: source for source in brief["sources"]}


# --- Rendering --------------------------------------------------------------


def render_sidebar():
    """Draw the sidebar controls and return the chosen settings.

    Returns {"live", "ticker", "filing_date", "collection_name", "run"}.

    Why: the live-mode toggle must be visibly disabled, with the reason, when
    no API key is set; the pipeline inputs only matter in live mode.
    """
    st.sidebar.header("Mode")
    key_present = has_api_key()
    live = st.sidebar.toggle(
        "Live mode",
        value=False,
        disabled=not key_present,
        help=(
            "Runs the full pipeline (needs Qdrant and API credits)."
            if key_present
            else "Set ANTHROPIC_API_KEY in .env to enable."
        ),
    )
    settings = {
        "live": live,
        "ticker": "AAPL",
        "filing_date": "2026-04-30",
        "collection_name": "earnings",
        "run": False,
    }
    if live:
        settings["ticker"] = st.sidebar.text_input("Ticker", "AAPL")
        settings["filing_date"] = st.sidebar.text_input("Filing date", "2026-04-30")
        settings["collection_name"] = st.sidebar.text_input("Collection", "earnings")
        settings["run"] = st.sidebar.button("Run pipeline", type="primary")
    return settings


def render_header(brief, is_sample):
    """Draw the headline, summary, and filing caption.

    Why: the headline and summary are the brief's main takeaway; the sample
    label keeps fixture content from being mistaken for real model output.
    """
    st.title(brief["headline"])
    caption = " · ".join(
        str(brief[key]) for key in ("ticker", "filing_date", "model") if key in brief
    )
    if caption:
        st.caption(caption)
    if is_sample:
        st.caption(":orange[Sample data, not model output.]")
    st.write(brief["summary"])


def render_scores(eval_scores):
    """Draw one metric tile per eval score, with None shown as "n/a".

    Why: readers should see grounding quality at a glance, and a score that
    wasn't computed must not look like a zero.
    """
    columns = st.columns(len(SCORE_LABELS))
    for column, (field, label) in zip(columns, SCORE_LABELS.items()):
        column.metric(label, format_score(eval_scores.get(field)))


def render_source(source):
    """Draw one source chunk with its labels and retrieval score.

    Why: showing the exact chunk lets a reader check the claim against the
    filing text it cites.
    """
    with st.container(border=True):
        st.caption(
            f"Source [{source['id']}] · chunk {source['chunk_index']} · "
            f"sentiment {source['sentiment_label']} · risk {source['risk_label']} · "
            f"score {source['score']:.2f}"
        )
        st.text(source["text"])


def render_claim(claim, section, index, sources):
    """Draw one claim, its unsupported badge, and its citation picker.

    Picking a citation shows that source chunk under the claim.

    Why: a claim's evidence sits right next to it, and claims with no valid
    citation are marked so they aren't read as grounded.
    """
    st.markdown(claim["text"])
    if claim.get("unsupported"):
        st.badge("Unsupported", icon=":material/warning:", color="orange")
    if not claim["citations"]:
        return
    picked = st.pills(
        "Citations",
        claim["citations"],
        selection_mode="single",
        format_func=lambda citation_id: f"[{citation_id}]",
        key=f"cite-{section}-{index}",
        label_visibility="collapsed",
    )
    if picked is not None:
        source = sources.get(picked)
        if source is None:
            st.warning(f"Source [{picked}] is not in this brief's sources.")
        else:
            render_source(source)


def render_claims(title, claims, section, sources):
    """Draw a section heading and each claim in it.

    Why: key findings and risks share the same layout, so one function draws
    both.
    """
    st.subheader(title)
    if not claims:
        st.caption("None.")
    for index, claim in enumerate(claims):
        render_claim(claim, section, index, sources)


def render_sentiment(brief):
    """Draw the sentiment overview paragraph.

    Why: it gives the brief's overall tone, which no single claim shows.
    """
    st.subheader("Sentiment")
    st.write(brief["sentiment_overview"] or "No sentiment overview.")


def render_citation_warnings(warnings):
    """List the brief's citation warnings in a collapsed expander.

    Hidden when there are none.

    Why: shows what validation removed (bad ids and stripped [n] markers) for
    readers who want to audit it, without cluttering the main view.
    """
    if not warnings:
        return
    with st.expander(f"Citation warnings ({len(warnings)})"):
        for warning in warnings:
            st.markdown(
                f"- **{warning['section']}[{warning['index']}]**: "
                f"invalid ids {warning['invalid_citations'] or 'none'}; "
                f"stripped markers {warning.get('stripped_markers') or 'none'}"
                + ("; **unsupported**" if warning["unsupported"] else "")
            )


def render_brief(payload, is_sample):
    """Draw a full brief from a {brief, eval_scores} payload.

    Why: fixture and live results share the same shape, so both modes use
    this one function.
    """
    brief = payload["brief"]
    sources = sources_by_id(brief)
    render_header(brief, is_sample)
    render_scores(payload["eval_scores"])
    render_claims("Key findings", brief["key_findings"], "key_findings", sources)
    render_claims("Risks", brief["risks"], "risks", sources)
    render_sentiment(brief)
    render_citation_warnings(brief["citation_warnings"])


def get_payload(settings):
    """Return (payload, is_sample) for the current mode, or (None, False).

    In live mode this runs the pipeline when Run is pressed and keeps the last
    result in session state; otherwise it loads the fixture.

    Why: each live run costs API calls, so a result is reused across reruns
    until the user runs again, instead of being cached or recomputed.
    """
    if not settings["live"]:
        return load_fixture(FIXTURE_PATH), True
    if settings["run"]:
        with st.spinner("Running pipeline (ingest, analysis, brief, eval)..."):
            payload, error = run_live(
                settings["ticker"].strip().upper(),
                settings["filing_date"].strip(),
                settings["collection_name"].strip(),
            )
        st.session_state["live_payload"] = payload
        st.session_state["live_error"] = error
    if st.session_state.get("live_error"):
        st.error(st.session_state["live_error"])
        return None, False
    if st.session_state.get("live_payload") is None:
        st.info("Live mode is on. Set the inputs and press Run pipeline.")
        return None, False
    return st.session_state["live_payload"], False


def main():
    """Lay out the page: sidebar, then the brief for the current mode.

    Why: the single entry point Streamlit runs on every rerun.
    """
    st.set_page_config(page_title="SignalScout", layout="wide")
    settings = render_sidebar()
    payload, is_sample = get_payload(settings)
    if payload is None:
        return
    missing = validate_payload(payload)
    if missing:
        st.error(f"Brief is missing required fields: {', '.join(missing)}")
        return
    render_brief(payload, is_sample)


if __name__ == "__main__":
    main()
