"""Tests for src/pipeline/edgar_client.py.

These tests stay offline: ticker_to_cik's network dependency is monkeypatched,
and find_recent_filings is a pure function fed a hand-built submissions fixture.
"""

from src.pipeline import edgar_client


def test_ticker_to_cik_returns_10_digit_string(monkeypatch):
    """ticker_to_cik should return a zero-padded 10-digit CIK string.

    Why: EDGAR's submissions API requires exactly this format, so we verify
    both the length and that every character is a digit.
    """
    fake_map = {
        "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    }
    monkeypatch.setattr(edgar_client, "load_ticker_cik_map", lambda: fake_map)

    cik = edgar_client.ticker_to_cik("AAPL")

    assert isinstance(cik, str)
    assert len(cik) == 10
    assert cik.isdigit()
    assert cik == "0000320193"


def test_find_recent_filings_only_returns_8k():
    """find_recent_filings should return only 8-K entries.

    Why: Phase 2 is scoped to 8-K filings, so non-8-K forms in the submissions
    document must be filtered out entirely.
    """
    submissions = {
        "filings": {
            "recent": {
                "accessionNumber": ["0001-24-001", "0001-24-002", "0001-24-003"],
                "filingDate": ["2024-05-01", "2024-04-01", "2024-03-01"],
                "form": ["8-K", "10-Q", "8-K"],
                "primaryDocument": ["a.htm", "b.htm", "c.htm"],
            }
        }
    }

    filings = edgar_client.find_recent_filings(submissions, form_type="8-K")

    assert len(filings) == 2
    assert all(f["form"] == "8-K" for f in filings)
