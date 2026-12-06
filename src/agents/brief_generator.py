"""Brief generation for SignalScout (Phase 6).

Turns an indexed earnings filing into a structured, citation-backed intelligence
brief. Retrieval runs a fixed set of topic queries against the filing's chunks
in Qdrant, the deduplicated chunks become a numbered RAG context, and Claude
writes the brief with inline [n] citations that reference those chunks.

Why a dedicated module: it keeps brief_node thin (one job: orchestrate) and
isolates the LLM/RAG logic so Phase 7's RAGAS harness can reuse the same
retrieved_chunks the brief was grounded in.
"""

import json
import os
import re

import anthropic
from dotenv import load_dotenv

from src.pipeline.vector_store import search

load_dotenv()

# Claude 3.5 Sonnet (the CLAUDE.md "primary" model) is retired; claude-sonnet-4-6
# is its current equivalent. Overridable via BRIEF_MODEL (e.g. claude-opus-4-8).
BRIEF_MODEL = os.getenv("BRIEF_MODEL", "claude-sonnet-4-6")

# One retrieval query per facet of an earnings brief. Running several targeted
# queries surfaces more relevant chunks than a single broad query would.
RETRIEVAL_QUERIES = [
    "quarterly revenue, net income, and earnings per share results",
    "forward guidance, outlook, and expectations for upcoming quarters",
    "gross and operating margins, profitability, and cost pressures",
    "risks, headwinds, macroeconomic environment, and challenges",
    "capital return: dividends, share buybacks, and cash flow",
    "business segment performance and growth drivers",
]

# Per-query retrieval depth; the union is deduplicated before it reaches Claude.
PER_QUERY_TOP_K = 4

# Cached Anthropic client; populated on first get_client() call.
_client = None

# JSON Schema the brief must conform to. Structured outputs guarantee valid,
# parseable JSON so brief_node never has to repair a malformed response.
BRIEF_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {
            "type": "string",
            "description": "One-sentence takeaway from the filing.",
        },
        "summary": {
            "type": "string",
            "description": "2-4 sentence executive summary of the quarter.",
        },
        "key_findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["text", "citations"],
                "additionalProperties": False,
            },
        },
        "sentiment_overview": {
            "type": "string",
            "description": "Overall tone of the filing and what drives it.",
        },
        "risks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["text", "citations"],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "headline",
        "summary",
        "key_findings",
        "sentiment_overview",
        "risks",
    ],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are an equity research analyst writing a concise earnings intelligence "
    "brief from excerpts of a company's SEC filing. Ground every factual claim "
    "ONLY in the numbered source excerpts provided; never invent figures or "
    "facts. Cite each claim with the bracketed source numbers it comes from "
    "(e.g. [1] or [2][5]). If the excerpts do not support a section, say so "
    "plainly rather than speculating. State only what the excerpts say. Do "
    "not add causes, trends, or characterizations (such as \"driven by\", "
    "\"rebounded\", \"reflecting\", or \"could pressure margins\") unless a "
    "cited excerpt uses them. If you infer something, write \"inference:\" "
    "before it. These rules apply to the headline, summary, and "
    "sentiment_overview as well as to key findings and risks."
)


def get_client():
    """Return a cached Anthropic client authenticated from the environment.

    Why: the client reads ANTHROPIC_API_KEY from the environment (never
    hardcoded), and reusing one instance avoids reconnecting on every call.
    """
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def retrieve_chunks(collection_name, ticker, filing_date):
    """Retrieve and deduplicate the filing's most relevant chunks.

    Runs each RETRIEVAL_QUERIES query scoped to this filing, merges the hits,
    keeps the highest-scoring instance of each chunk, and numbers them from 1 in
    document order. Each returned dict gains a `citation_id` used in the brief.

    Why: a single query misses facets of a filing; several topic queries give
    broader coverage, and stable document-order numbering makes citations
    readable and reproducible.
    """
    best_by_index = {}
    for query in RETRIEVAL_QUERIES:
        for hit in search(
            collection_name,
            query,
            top_k=PER_QUERY_TOP_K,
            ticker=ticker,
            filing_date=filing_date,
        ):
            index = hit["chunk_index"]
            existing = best_by_index.get(index)
            if existing is None or hit["score"] > existing["score"]:
                best_by_index[index] = hit

    ordered = sorted(best_by_index.values(), key=lambda h: h["chunk_index"])
    for citation_id, chunk in enumerate(ordered, start=1):
        chunk["citation_id"] = citation_id
    return ordered


def build_context(chunks):
    """Render retrieved chunks into a numbered context block for the prompt.

    Why: the brief cites sources by number, so the prompt must present each
    chunk with the same number (its citation_id) the model should cite.
    """
    return "\n\n".join(
        f"[{chunk['citation_id']}] (sentiment={chunk['sentiment_label']}, "
        f"risk={chunk['risk_label']})\n{chunk['text']}"
        for chunk in chunks
    )


def _empty_brief(ticker, filing_date):
    """Return a brief placeholder when no chunks were retrieved.

    Why: if the filing has no indexed chunks (e.g. nothing matched the filter),
    we must not call the LLM with an empty context; we return an explicit,
    well-formed brief instead so the graph still completes.
    """
    return {
        "ticker": ticker,
        "filing_date": filing_date,
        "model": BRIEF_MODEL,
        "headline": "No indexed content available for this filing.",
        "summary": (
            "No chunks were retrieved for this filing, so no brief could be "
            "generated."
        ),
        "key_findings": [],
        "sentiment_overview": "",
        "risks": [],
        "sources": [],
        "citation_warnings": [],
        "field_warnings": [],
        "style_warnings": [],
    }


def _format_sources(chunks):
    """Build the citation map (source number -> chunk metadata) for the brief.

    Why: readers and the Phase 7 eval need to resolve each [n] citation back to
    the exact excerpt it was drawn from, so we attach the sources to the brief
    rather than relying on the model to echo them.
    """
    return [
        {
            "id": chunk["citation_id"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "sentiment_label": chunk["sentiment_label"],
            "risk_label": chunk["risk_label"],
            "score": chunk["score"],
        }
        for chunk in chunks
    ]


# Brief sections whose claims carry citation lists that must be validated.
CITED_SECTIONS = ("key_findings", "risks")

# Free-text brief fields with no citations list; only their inline [n]
# markers are checked.
TEXT_FIELDS = ("headline", "summary", "sentiment_overview")

# Causal/characterizing phrases the prompt forbids unless an excerpt uses them.
# Matched case-insensitively as whole words, so "Fueled" hits but "refueled"
# does not.
BANNED_PHRASES = ("driven by", "rebounded", "reflecting", "fueled")
BANNED_PHRASE_PATTERNS = [
    (phrase, re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE))
    for phrase in BANNED_PHRASES
]

# An inline citation marker like "[3]", plus any whitespace before it, so
# stripping a marker doesn't leave a double space or a space before ".".
CITATION_MARKER = re.compile(r"\s*\[(\d+)\]")


def _check_stop_reason(response):
    """Raise RuntimeError if the response did not finish normally.

    Why: a max_tokens cutoff leaves truncated (unparseable) JSON and a refusal
    returns no brief at all; failing loudly with the cause beats an opaque
    JSONDecodeError further down.
    """
    if response.stop_reason == "max_tokens":
        raise RuntimeError(
            "Brief generation hit max_tokens before finishing; the JSON is "
            "truncated. Raise max_tokens or shrink the retrieved context."
        )
    if response.stop_reason == "refusal":
        raise RuntimeError("Model refused to generate the brief (stop_reason=refusal).")


def _strip_invalid_markers(text, valid_ids):
    """Remove inline [n] markers whose n is not a valid citation id.

    Returns (cleaned_text, stripped_ids), with stripped_ids in text order.
    Valid markers are left exactly as written; the result is strip()ped so a
    removed leading marker doesn't leave a leading space.

    Why: cleaning the citations list alone would leave a dangling [17] in the
    text, pointing readers at a source that doesn't exist.
    """
    stripped = []

    def _replace(match):
        citation_id = int(match.group(1))
        if citation_id in valid_ids:
            return match.group(0)
        stripped.append(citation_id)
        return ""

    return CITATION_MARKER.sub(_replace, text).strip(), stripped


def _validate_claim(claim, valid_ids):
    """Strip invalid citation ids from one claim's list and text, in place.

    Returns (invalid_ids, stripped_markers, unsupported): ids removed from the
    citations list, ids whose [n] markers were removed from the text, and
    whether the claim is left with no valid citation. Sets
    claim["unsupported"] = True in that case.

    Why: a citation that points at no retrieved chunk can't be traced to a
    source, and a claim with no valid citation is ungrounded, so readers and
    the Phase 7 eval need it marked.
    """
    invalid = [c for c in claim["citations"] if c not in valid_ids]
    claim["citations"] = [c for c in claim["citations"] if c in valid_ids]
    claim["text"], stripped = _strip_invalid_markers(claim["text"], valid_ids)
    unsupported = not claim["citations"]
    if unsupported:
        claim["unsupported"] = True
    return invalid, stripped, unsupported


def _validate_citations(brief, valid_ids):
    """Validate every cited claim and record problems in citation_warnings.

    Each warning is {section, index, invalid_citations, stripped_markers,
    unsupported}, emitted for any claim that lost ids from its list or text,
    or has no valid citation left.

    Why: the model can cite numbers that weren't in the context; checking
    after generation guarantees every surviving [n] resolves to a source.
    """
    warnings = []
    for section in CITED_SECTIONS:
        for index, claim in enumerate(brief[section]):
            invalid, stripped, unsupported = _validate_claim(claim, valid_ids)
            if invalid or stripped or unsupported:
                warnings.append(
                    {
                        "section": section,
                        "index": index,
                        "invalid_citations": invalid,
                        "stripped_markers": stripped,
                        "unsupported": unsupported,
                    }
                )
    brief["citation_warnings"] = warnings


def _validate_text_fields(brief, valid_ids):
    """Strip invalid [n] markers from the free-text fields, in place.

    Records each affected field in brief["field_warnings"] as {field,
    stripped_markers}; the list is always set, and empty when clean.

    Why: the headline, summary, and sentiment overview can cite sources
    inline too, and a bad marker there misleads readers just as much as one
    in a claim.
    """
    warnings = []
    for field in TEXT_FIELDS:
        brief[field], stripped = _strip_invalid_markers(brief[field], valid_ids)
        if stripped:
            warnings.append({"field": field, "stripped_markers": stripped})
    brief["field_warnings"] = warnings


def _find_banned_phrases(text):
    """Return the BANNED_PHRASES that occur in text, in BANNED_PHRASES order.

    Why: one place defines how a phrase matches (whole word, any case), so
    every field is linted the same way.
    """
    return [phrase for phrase, pattern in BANNED_PHRASE_PATTERNS if pattern.search(text)]


def _lint_style(brief):
    """Record banned-phrase hits in brief["style_warnings"].

    Scans the free-text fields and every claim in the cited sections. Each hit
    is {field, index, phrase}, with index None for free-text fields. The list
    is always set, and empty when clean. Text is flagged, not changed.

    Why: the prompt forbids added causes and characterizations, but the model
    may still use them; flagging hits lets a reader (or a later eval) check
    them against the cited excerpts.
    """
    warnings = []
    for field in TEXT_FIELDS:
        for phrase in _find_banned_phrases(brief[field]):
            warnings.append({"field": field, "index": None, "phrase": phrase})
    for section in CITED_SECTIONS:
        for index, claim in enumerate(brief[section]):
            for phrase in _find_banned_phrases(claim["text"]):
                warnings.append({"field": section, "index": index, "phrase": phrase})
    brief["style_warnings"] = warnings


def generate_brief(ticker, filing_date, collection_name):
    """Generate a cited intelligence brief for one filing.

    Retrieves the filing's chunks, has Claude write a structured brief grounded
    in them (inline [n] citations), and returns (brief, retrieved_chunks). The
    brief is a dict matching BRIEF_SCHEMA plus ticker/filing_date/model/sources;
    retrieved_chunks is the numbered chunk list the brief was grounded in.

    Why: this is the Phase 6 entry point that replaces the brief_node stub,
    producing the citation-backed brief the pipeline exists to deliver.
    """
    # Tickers are stored uppercase in Qdrant; normalize so "aapl" still matches.
    ticker = ticker.upper()
    chunks = retrieve_chunks(collection_name, ticker, filing_date)
    if not chunks:
        return _empty_brief(ticker, filing_date), []

    context = build_context(chunks)
    user_prompt = (
        f"Company ticker: {ticker}\nFiling date: {filing_date}\n\n"
        f"Source excerpts:\n\n{context}\n\n"
        "Write the earnings intelligence brief as structured JSON."
    )

    response = get_client().messages.create(
        model=BRIEF_MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
        output_config={"format": {"type": "json_schema", "schema": BRIEF_SCHEMA}},
    )

    _check_stop_reason(response)
    # On a normal stop, structured outputs guarantee schema-valid JSON.
    text = next(block.text for block in response.content if block.type == "text")
    brief = json.loads(text)
    valid_ids = {chunk["citation_id"] for chunk in chunks}
    _validate_citations(brief, valid_ids)
    _validate_text_fields(brief, valid_ids)
    _lint_style(brief)

    brief["ticker"] = ticker
    brief["filing_date"] = filing_date
    brief["model"] = BRIEF_MODEL
    brief["sources"] = _format_sources(chunks)
    return brief, chunks
