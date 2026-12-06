"""Tests for src/agents/brief_generator.py — retrieval, context, generation.

search() and the Anthropic client are monkeypatched so these run offline and
never spend API credits.
"""

import json
from types import SimpleNamespace

import pytest

from src.agents import brief_generator


def _hit(chunk_index, score, text=None):
    """Build a fake search() hit for one chunk.

    Why: keeps each test focused on retrieval logic instead of payload noise.
    """
    return {
        "score": score,
        "text": text or f"chunk {chunk_index}",
        "ticker": "AAPL",
        "filing_date": "2026-04-30",
        "sentiment_label": "neutral",
        "risk_label": "guidance",
        "chunk_index": chunk_index,
    }


class _FakeMessages:
    """Records messages.create kwargs and returns a canned JSON response."""

    def __init__(self, payload, stop_reason="end_turn"):
        self.payload = payload
        self.stop_reason = stop_reason
        self.calls = []

    def create(self, **kwargs):
        """Return a response whose single text block holds the payload JSON.

        Why: mirrors the structured-output response shape generate_brief parses.
        """
        self.calls.append(kwargs)
        block = SimpleNamespace(type="text", text=json.dumps(self.payload))
        return SimpleNamespace(content=[block], stop_reason=self.stop_reason)


BRIEF_PAYLOAD = {
    "headline": "Revenue up",
    "summary": "A strong quarter.",
    "key_findings": [{"text": "Revenue grew [1].", "citations": [1]}],
    "sentiment_overview": "Positive.",
    "risks": [{"text": "FX headwinds [2].", "citations": [2]}],
}


def test_retrieve_chunks_dedupes_keeps_best_and_numbers_in_doc_order(monkeypatch):
    """Duplicate chunks collapse to the best score and get doc-order ids.

    Why: citations must be stable and unique — one [n] per chunk, numbered by
    position in the filing rather than by retrieval rank.
    """
    hits = [_hit(5, 0.4), _hit(2, 0.6), _hit(5, 0.9)]
    calls = []

    def fake_search(collection, query, top_k, ticker, filing_date):
        calls.append((ticker, filing_date))
        return [dict(h) for h in hits]

    monkeypatch.setattr(brief_generator, "search", fake_search)

    chunks = brief_generator.retrieve_chunks("earnings", "AAPL", "2026-04-30")

    assert [c["chunk_index"] for c in chunks] == [2, 5]
    assert [c["citation_id"] for c in chunks] == [1, 2]
    assert chunks[1]["score"] == 0.9
    assert len(calls) == len(brief_generator.RETRIEVAL_QUERIES)
    assert set(calls) == {("AAPL", "2026-04-30")}


def test_build_context_numbers_each_chunk():
    """Each chunk appears in the context under its citation_id.

    Why: the model cites by these numbers, so they must match the sources map.
    """
    chunks = [dict(_hit(0, 0.5, "alpha"), citation_id=1),
              dict(_hit(3, 0.5, "beta"), citation_id=2)]

    context = brief_generator.build_context(chunks)

    assert context.index("[1]") < context.index("alpha")
    assert context.index("[2]") < context.index("beta")


def test_generate_brief_empty_retrieval_skips_llm(monkeypatch):
    """No retrieved chunks yields a placeholder brief and no API call.

    Why: calling the LLM with an empty context would invite hallucination.
    """
    monkeypatch.setattr(brief_generator, "search", lambda *a, **k: [])
    monkeypatch.setattr(
        brief_generator,
        "get_client",
        lambda: (_ for _ in ()).throw(AssertionError("LLM must not be called")),
    )

    brief, chunks = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    assert chunks == []
    assert brief["sources"] == []
    assert brief["field_warnings"] == []
    assert brief["style_warnings"] == []
    assert set(BRIEF_PAYLOAD) <= set(brief)


def test_generate_brief_parses_response_and_attaches_sources(monkeypatch):
    """The LLM JSON is parsed and enriched with metadata and sources.

    Why: downstream consumers (API, Phase 7 eval) rely on ticker, model and a
    sources list that resolves every [n] citation.
    """
    monkeypatch.setattr(
        brief_generator, "search", lambda *a, **k: [_hit(0, 0.8), _hit(4, 0.7)]
    )
    messages = _FakeMessages(BRIEF_PAYLOAD)
    monkeypatch.setattr(
        brief_generator, "get_client", lambda: SimpleNamespace(messages=messages)
    )

    brief, chunks = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    assert brief["headline"] == "Revenue up"
    assert brief["ticker"] == "AAPL"
    assert brief["model"] == brief_generator.BRIEF_MODEL
    assert [s["id"] for s in brief["sources"]] == [1, 2]
    assert len(chunks) == 2
    (call,) = messages.calls
    assert call["output_config"]["format"]["schema"] is brief_generator.BRIEF_SCHEMA
    assert "[2]" in call["messages"][0]["content"]


def _patch_generation(monkeypatch, payload, stop_reason="end_turn"):
    """Patch search (two chunks -> ids 1, 2) and the client; return the fake.

    Why: the citation and stop_reason tests share this setup and differ only
    in the model's canned response.
    """
    monkeypatch.setattr(
        brief_generator, "search", lambda *a, **k: [_hit(0, 0.8), _hit(4, 0.7)]
    )
    messages = _FakeMessages(payload, stop_reason)
    monkeypatch.setattr(
        brief_generator, "get_client", lambda: SimpleNamespace(messages=messages)
    )
    return messages


def test_generate_brief_removes_and_warns_on_invalid_citation(monkeypatch):
    """A citation id outside the retrieved set is stripped and reported.

    Why: every surviving [n] must resolve to a source the brief was grounded in.
    """
    payload = dict(
        BRIEF_PAYLOAD,
        key_findings=[{"text": "Revenue grew [1][9].", "citations": [1, 9]}],
    )
    _patch_generation(monkeypatch, payload)

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    claim = brief["key_findings"][0]
    assert claim["citations"] == [1]
    assert claim["text"] == "Revenue grew [1]."
    assert "unsupported" not in claim
    assert brief["citation_warnings"] == [
        {
            "section": "key_findings",
            "index": 0,
            "invalid_citations": [9],
            "stripped_markers": [9],
            "unsupported": False,
        }
    ]


def test_generate_brief_flags_claim_with_no_valid_citations(monkeypatch):
    """A claim left with zero valid citations is marked unsupported.

    Why: an uncited claim is ungrounded, and Phase 7 / readers must see that.
    """
    payload = dict(
        BRIEF_PAYLOAD,
        risks=[{"text": "Tariffs [7].", "citations": [7]}],
    )
    _patch_generation(monkeypatch, payload)

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    claim = brief["risks"][0]
    assert claim["citations"] == []
    assert claim["unsupported"] is True
    assert claim["text"] == "Tariffs."
    assert brief["citation_warnings"] == [
        {
            "section": "risks",
            "index": 0,
            "invalid_citations": [7],
            "stripped_markers": [7],
            "unsupported": True,
        }
    ]


def test_generate_brief_valid_citations_produce_no_warnings(monkeypatch):
    """A fully valid brief gets an empty citation_warnings list.

    Why: consumers can rely on the key always existing, empty when clean.
    """
    _patch_generation(monkeypatch, BRIEF_PAYLOAD)

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    assert brief["citation_warnings"] == []


def test_generate_brief_raises_on_max_tokens(monkeypatch):
    """A max_tokens stop raises RuntimeError instead of a JSON parse error.

    Why: truncated output should fail with the real cause, not JSONDecodeError.
    """
    _patch_generation(monkeypatch, BRIEF_PAYLOAD, stop_reason="max_tokens")

    with pytest.raises(RuntimeError, match="max_tokens"):
        brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")


def test_generate_brief_uppercases_ticker(monkeypatch):
    """A lowercase ticker is normalized before retrieval and in the brief.

    Why: Qdrant payload matching is case-sensitive; "aapl" must still hit.
    """
    seen = []

    def fake_search(collection, query, top_k, ticker, filing_date):
        seen.append(ticker)
        return []

    monkeypatch.setattr(brief_generator, "search", fake_search)

    brief, _ = brief_generator.generate_brief("aapl", "2026-04-30", "earnings")

    assert set(seen) == {"AAPL"}
    assert brief["ticker"] == "AAPL"


# Marker tests use valid ids {1, 2}: _patch_generation retrieves two chunks.


def test_generate_brief_strips_fake_marker_from_text(monkeypatch):
    """A fake [17] in the claim text is removed and recorded.

    Why: a dangling [17] would point readers at a source that doesn't exist,
    even after the citations list is cleaned.
    """
    payload = dict(
        BRIEF_PAYLOAD,
        key_findings=[{"text": "Margins expanded [17].", "citations": [1]}],
    )
    _patch_generation(monkeypatch, payload)

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    assert brief["key_findings"][0]["text"] == "Margins expanded."
    (warning,) = brief["citation_warnings"]
    assert warning["stripped_markers"] == [17]
    assert warning["invalid_citations"] == []
    assert warning["unsupported"] is False


def test_generate_brief_keeps_valid_marker_in_text(monkeypatch):
    """A valid [2] marker survives untouched and raises no warning.

    Why: stripping must only remove bad markers, never real citations.
    """
    payload = dict(
        BRIEF_PAYLOAD,
        key_findings=[{"text": "Services hit a record [2].", "citations": [2]}],
        risks=[],
    )
    _patch_generation(monkeypatch, payload)

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    assert brief["key_findings"][0]["text"] == "Services hit a record [2]."
    assert brief["citation_warnings"] == []


def test_generate_brief_reduces_mixed_markers_to_valid_ones(monkeypatch):
    """Adjacent markers [2][17] become just [2].

    Why: the model often stacks citations; only the invalid one may go.
    """
    payload = dict(
        BRIEF_PAYLOAD,
        key_findings=[{"text": "EPS rose [2][17].", "citations": [2, 17]}],
        risks=[],
    )
    _patch_generation(monkeypatch, payload)

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    claim = brief["key_findings"][0]
    assert claim["text"] == "EPS rose [2]."
    assert claim["citations"] == [2]
    (warning,) = brief["citation_warnings"]
    assert warning["stripped_markers"] == [17]
    assert warning["invalid_citations"] == [17]


# Free-text field tests: valid ids are {1, 2} (see _patch_generation).


def test_generate_brief_strips_fake_marker_from_summary(monkeypatch):
    """A fake [17] in the summary is removed and recorded in field_warnings.

    Why: free-text fields can cite inline too, and a dangling [17] there
    points readers at a source that doesn't exist.
    """
    _patch_generation(
        monkeypatch, dict(BRIEF_PAYLOAD, summary="Revenue rose sharply [17].")
    )

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    assert brief["summary"] == "Revenue rose sharply."
    assert brief["field_warnings"] == [
        {"field": "summary", "stripped_markers": [17]}
    ]


def test_generate_brief_keeps_valid_marker_in_summary(monkeypatch):
    """A valid [2] in the summary survives and field_warnings stays empty.

    Why: only bad markers may be removed, and the key is always present.
    """
    _patch_generation(
        monkeypatch, dict(BRIEF_PAYLOAD, summary="Revenue rose sharply [2].")
    )

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    assert brief["summary"] == "Revenue rose sharply [2]."
    assert brief["field_warnings"] == []


def test_generate_brief_leading_marker_leaves_no_leading_space(monkeypatch):
    """Removing a leading [17] leaves no leading whitespace.

    Why: the marker pattern eats whitespace before a marker, not after it, so
    the cleaned text must be strip()ped.
    """
    _patch_generation(
        monkeypatch, dict(BRIEF_PAYLOAD, headline="[17] Record quarter.")
    )

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    assert brief["headline"] == "Record quarter."
    assert brief["field_warnings"] == [
        {"field": "headline", "stripped_markers": [17]}
    ]


# Style lint tests (banned causal/characterizing phrases).


def test_generate_brief_records_banned_phrase_hits(monkeypatch):
    """Banned phrases in free-text fields and claims land in style_warnings.

    Covers a free-text field (index None), a claim (with its index), and a
    capitalized match. Text is flagged but left unchanged.

    Why: the prompt forbids added causes and characterizations, so any that
    slip through must be visible for review.
    """
    payload = dict(
        BRIEF_PAYLOAD,
        headline="Fueled by iPhone, revenue grew.",
        summary="Revenue rose, driven by Services [1].",
        risks=[{"text": "Margins rebounded [2].", "citations": [2]}],
    )
    _patch_generation(monkeypatch, payload)

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    assert brief["style_warnings"] == [
        {"field": "headline", "index": None, "phrase": "fueled"},
        {"field": "summary", "index": None, "phrase": "driven by"},
        {"field": "risks", "index": 0, "phrase": "rebounded"},
    ]
    assert brief["headline"] == "Fueled by iPhone, revenue grew."


def test_generate_brief_clean_text_has_empty_style_warnings(monkeypatch):
    """A brief with no banned phrases gets style_warnings == [].

    Also checks whole-word matching: "refueled" does not hit "fueled".

    Why: consumers rely on the key always existing, and the lint must not
    flag words that only contain a banned phrase.
    """
    payload = dict(BRIEF_PAYLOAD, summary="The company refueled its buyback [1].")
    _patch_generation(monkeypatch, payload)

    brief, _ = brief_generator.generate_brief("AAPL", "2026-04-30", "earnings")

    assert brief["style_warnings"] == []
