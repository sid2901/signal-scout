"""SEC EDGAR client for SignalScout.

Downloads recent earnings-related filings (8-K) from SEC EDGAR and stores
the raw HTML under data/raw/. Every network call goes through a rate-limited
GET wrapper so we stay within SEC's published request limits.
"""

import logging
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# SEC asks clients to stay under ~10 requests/second; ~0.11s spacing keeps us
# comfortably below that ceiling with a small safety margin.
SEC_RATE_LIMIT_DELAY = 0.11

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVES_URL = (
    "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession}/{document}"
)
INDEX_URL = (
    "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession}/index.json"
)

# data/raw/ relative to the project root (this file lives in src/pipeline/).
RAW_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# Tracks the time of the last outbound request so we can space calls out.
_last_request_time = 0.0


def build_headers():
    """Build SEC-compliant HTTP request headers.

    Why: EDGAR rejects requests that lack a descriptive User-Agent, so we read
    it from SEC_USER_AGENT in the environment rather than hardcoding it.
    """
    user_agent = os.getenv("SEC_USER_AGENT")
    if not user_agent:
        raise RuntimeError(
            "SEC_USER_AGENT is not set; add it to your .env file "
            '(e.g. "SignalScout your-name@email.com").'
        )
    return {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}


def _rate_limited_get(url):
    """Perform a GET request while respecting SEC's rate limit.

    Why: SEC throttles clients that exceed ~10 requests/second, so we sleep
    just long enough between calls to stay under that ceiling and avoid bans.
    """
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < SEC_RATE_LIMIT_DELAY:
        time.sleep(SEC_RATE_LIMIT_DELAY - elapsed)
    response = requests.get(url, headers=build_headers(), timeout=30)
    _last_request_time = time.monotonic()
    response.raise_for_status()
    return response


def load_ticker_cik_map():
    """Fetch SEC's master ticker-to-CIK lookup table.

    Why: CIK numbers (not tickers) are EDGAR's primary key, so every lookup
    starts from this canonical mapping that the SEC publishes.
    """
    response = _rate_limited_get(TICKER_MAP_URL)
    return response.json()


def ticker_to_cik(ticker):
    """Resolve a ticker symbol to its zero-padded 10-digit CIK string.

    Why: EDGAR's submissions API requires the CIK as a 10-digit, zero-padded
    string, so we translate the human-friendly ticker into that exact format.
    """
    ticker = ticker.upper()
    ticker_map = load_ticker_cik_map()
    for entry in ticker_map.values():
        if entry["ticker"] == ticker:
            return str(entry["cik_str"]).zfill(10)
    raise ValueError(f"Ticker '{ticker}' not found in SEC ticker map.")


def get_submissions(cik):
    """Fetch a company's filing-history metadata from EDGAR.

    Why: this submissions document lists every recent filing and its form
    type, which is the source we filter to find earnings (8-K) filings.
    """
    url = SUBMISSIONS_URL.format(cik=cik)
    response = _rate_limited_get(url)
    return response.json()


def find_recent_filings(submissions, form_type="8-K", limit=5):
    """Filter a submissions document to the most recent filings of one form type.

    Why: a company files many form types; for earnings intelligence we only
    want 8-K filings, returned newest-first and capped at `limit`.
    """
    recent = submissions["filings"]["recent"]
    filings = []
    for i in range(len(recent["accessionNumber"])):
        if recent["form"][i] != form_type:
            continue
        filings.append(
            {
                "accession_number": recent["accessionNumber"][i],
                "filing_date": recent["filingDate"][i],
                "form": recent["form"][i],
                "primary_document": recent["primaryDocument"][i],
            }
        )
        if len(filings) >= limit:
            break
    return filings


def build_filing_url(cik, accession_number, document):
    """Construct the public archive URL for a specific filing document.

    Why: EDGAR archive URLs need the CIK without leading zeros and the
    accession number with its dashes removed, so we normalize both here.
    """
    cik_int = int(cik)
    accession = accession_number.replace("-", "")
    return ARCHIVES_URL.format(cik_int=cik_int, accession=accession, document=document)


def get_exhibit_document(cik, accession_number):
    """Find the EX-99.1 exhibit's filename within a filing.

    Why: earnings press releases live in the EX-99.1 exhibit, not the 8-K
    cover (the primaryDocument), so we read the filing's document index to
    locate that exhibit. Returns the filename, or None if the filing has no
    EX-99.1 exhibit so the caller can fall back to the primary document.
    """
    cik_int = int(cik)
    accession = accession_number.replace("-", "")
    index_url = INDEX_URL.format(cik_int=cik_int, accession=accession)
    items = _rate_limited_get(index_url).json()["directory"]["item"]
    for item in items:
        name = item["name"]
        if name.lower().endswith((".htm", ".html")) and "99" in name.lower():
            return name
    return None


def download_filing(url, dest_path):
    """Download one filing's HTML and write it to disk.

    Why: persisting the raw HTML to data/raw/ lets the rest of the pipeline
    re-process filings offline without hitting SEC servers again.
    """
    response = _rate_limited_get(url)
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(response.text, encoding="utf-8")
    return dest_path


def download_filing_for(cik, filing, ticker):
    """Download one filing (EX-99.1 exhibit, else 8-K cover) given its metadata.

    Why: isolates the per-filing download (exhibit lookup, fallback, URL build,
    save) so both the bulk fetcher and the agent layer can download a single
    filing from a metadata dict without re-implementing the logic.
    """
    accession = filing["accession_number"]
    # Prefer the EX-99.1 exhibit (the earnings press release); fall back to the
    # 8-K cover document if this filing has no such exhibit.
    document = get_exhibit_document(cik, accession)
    if document is None:
        logger.warning(
            "No EX-99.1 exhibit for %s %s; falling back to primary document %s.",
            ticker.upper(),
            accession,
            filing["primary_document"],
        )
        document = filing["primary_document"]
    url = build_filing_url(cik, accession, document)
    filename = f"{ticker.upper()}_{filing['filing_date']}_{accession}.html"
    return download_filing(url, RAW_DATA_DIR / filename)


def fetch_filings_for_ticker(ticker, form_type="8-K", limit=5):
    """Download a ticker's recent filings end-to-end.

    Why: this is the public entry point that chains CIK lookup, filing
    discovery, and download so callers only need to supply a ticker symbol.
    """
    cik = ticker_to_cik(ticker)
    submissions = get_submissions(cik)
    filings = find_recent_filings(submissions, form_type=form_type, limit=limit)
    return [download_filing_for(cik, filing, ticker) for filing in filings]
