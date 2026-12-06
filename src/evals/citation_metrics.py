"""Offline citation metrics for SignalScout briefs (Phase 7, part 1).

Scores a generated brief against the chunks it was grounded in, with no LLM or
network call: how many of its citations resolve to a retrieved chunk (the
"citation resolution rate", field `citation_validity`) and how many of its
claims carry at least one valid citation (`citation_coverage`).

Why offline first: these checks are cheap and deterministic, so every pipeline
run gets a grounding signal before the RAGAS step (faithfulness/relevance)
exists. Those two fields stay None until then, so a missing score is never
mistaken for a bad one.
"""

from src.agents.brief_generator import CITED_SECTIONS
from src.agents.state import EvalScores


def _cited_claims(brief):
    """Return every claim in the brief's cited sections (key_findings + risks).

    Why: both metrics are computed over the same claim set, so it is gathered
    in one place; missing sections are treated as empty.
    """
    return [claim for section in CITED_SECTIONS for claim in brief.get(section, [])]


def _valid_ids(retrieved_chunks):
    """Return the set of citation_ids the brief was grounded in.

    Why: a citation is only valid if it points at a chunk that was actually in
    the generation context.
    """
    return {chunk["citation_id"] for chunk in retrieved_chunks}


def count_citations(brief, valid_ids):
    """Count (valid, invalid) citations across all cited claims.

    Valid citations are ids on the claims that are in valid_ids. Invalid is the
    larger of the ids on the claims that are not in valid_ids (direct) and the
    ids recorded in citation_warnings (removed by validation).

    Why: a validated brief has already had its invalid ids removed, so only
    the warnings record them; a brief that skipped validation still carries
    them on its claims. Taking the max counts them either way, so neither kind
    of brief gets an inflated score.
    """
    valid = 0
    direct_invalid = 0
    for claim in _cited_claims(brief):
        for citation in claim["citations"]:
            if citation in valid_ids:
                valid += 1
            else:
                direct_invalid += 1
    warnings_invalid = sum(
        len(warning["invalid_citations"])
        for warning in brief.get("citation_warnings", [])
    )
    return valid, max(direct_invalid, warnings_invalid)


def citation_validity(brief, retrieved_chunks):
    """Return the citation resolution rate: valid / (valid + invalid).

    Returns None when the brief made no citations at all.

    Why: it measures how often the model cites a source that exists. With no
    citations the rate is undefined, and None keeps that apart from a real 0.0.
    """
    valid, invalid = count_citations(brief, _valid_ids(retrieved_chunks))
    total = valid + invalid
    if total == 0:
        return None
    return valid / total


def citation_coverage(brief, retrieved_chunks):
    """Return the fraction of claims with at least one valid citation.

    Returns None when the brief has no claims.

    Why: a claim with no valid citation is ungrounded; coverage shows how much
    of the brief can be traced back to the filing.
    """
    claims = _cited_claims(brief)
    if not claims:
        return None
    valid_ids = _valid_ids(retrieved_chunks)
    supported = sum(
        1 for claim in claims if any(c in valid_ids for c in claim["citations"])
    )
    return supported / len(claims)


def compute_offline_scores(brief, retrieved_chunks) -> EvalScores:
    """Assemble EvalScores from the offline citation metrics.

    faithfulness and relevance are None until the RAGAS step is added.

    Why: eval_node needs one call that returns a complete, well-typed score
    dict, with unscored RAGAS fields kept as None rather than 0.0.
    """
    return {
        "faithfulness": None,
        "relevance": None,
        "citation_validity": citation_validity(brief, retrieved_chunks),
        "citation_coverage": citation_coverage(brief, retrieved_chunks),
    }
