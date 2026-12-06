"""Tests for src/evals/citation_metrics.py — offline citation scoring.

Pure functions over plain dicts, so no patching is needed.
"""

from src.evals import citation_metrics

# Chunks with citation_ids 1-3, as retrieve_chunks would number them.
CHUNKS = [{"citation_id": i, "text": f"chunk {i}"} for i in (1, 2, 3)]


def _claim(*citations):
    """Build one claim dict with the given citation ids.

    Why: keeps test briefs short and readable.
    """
    return {"text": "claim", "citations": list(citations)}


def test_validity_counts_warned_invalid_ids():
    """3 valid ids + 1 id removed by validation gives 0.75.

    Why: a validated brief has already dropped its invalid ids, so they must
    be recovered from citation_warnings or the rate would read 1.0.
    """
    brief = {
        "key_findings": [_claim(1, 2)],
        "risks": [_claim(3)],
        "citation_warnings": [
            {"section": "key_findings", "index": 0,
             "invalid_citations": [9], "unsupported": False},
        ],
    }

    assert citation_metrics.citation_validity(brief, CHUNKS) == 0.75


def test_validity_counts_invalid_ids_on_unvalidated_brief():
    """Invalid ids still on the claims count even with no warnings.

    Why: a brief that skipped validation has no citation_warnings; without the
    direct check its bad citations would be ignored and it would be
    over-scored.
    """
    brief = {
        "key_findings": [_claim(1, 7)],
        "risks": [_claim(8)],
    }

    assert citation_metrics.citation_validity(brief, CHUNKS) == 1 / 3


def test_count_citations_takes_max_of_direct_and_warned_invalid():
    """Invalid count is max(direct, warned), not their sum.

    Why: if a brief has both, the same bad ids may be recorded in both places;
    adding them would count them twice.
    """
    brief = {
        "key_findings": [_claim(1, 9)],
        "risks": [],
        "citation_warnings": [
            {"section": "key_findings", "index": 0,
             "invalid_citations": [9, 10], "unsupported": False},
        ],
    }

    assert citation_metrics.count_citations(brief, {1, 2, 3}) == (1, 2)


def test_validity_none_and_coverage_zero_when_nothing_cited():
    """A brief with claims but no citations: validity None, coverage 0.0.

    Why: with nothing cited the rate is undefined (None), but having claims
    with no support is a real 0.0 coverage.
    """
    brief = {"key_findings": [_claim()], "risks": [_claim()], "citation_warnings": []}

    assert citation_metrics.citation_validity(brief, CHUNKS) is None
    assert citation_metrics.citation_coverage(brief, CHUNKS) == 0.0


def test_coverage_counts_claims_with_a_valid_citation_across_sections():
    """Coverage counts claims in key_findings and risks with >=1 valid id.

    Why: both sections hold claims, and a claim citing only bad ids is
    unsupported.
    """
    brief = {
        "key_findings": [_claim(1), _claim(9)],
        "risks": [_claim(2, 9), _claim()],
    }

    assert citation_metrics.citation_coverage(brief, CHUNKS) == 0.5


def test_placeholder_brief_scores_none():
    """The empty-filing placeholder brief gets None for both metrics.

    Why: with no claims and no chunks there is nothing to score, and that
    must not show up as a failure.
    """
    brief = {"key_findings": [], "risks": [], "citation_warnings": []}

    scores = citation_metrics.compute_offline_scores(brief, [])

    assert scores["citation_validity"] is None
    assert scores["citation_coverage"] is None


def test_ragas_fields_are_none_not_zero():
    """faithfulness and relevance are None until RAGAS exists.

    Why: a 0.0 would look like a failing score; `is None` makes sure 0.0
    can't pass this test.
    """
    brief = {"key_findings": [_claim(1)], "risks": [], "citation_warnings": []}

    scores = citation_metrics.compute_offline_scores(brief, CHUNKS)

    assert scores["faithfulness"] is None
    assert scores["relevance"] is None
    assert scores["citation_validity"] == 1.0
    assert scores["citation_coverage"] == 1.0
