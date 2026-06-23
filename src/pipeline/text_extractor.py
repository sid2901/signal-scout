"""HTML-to-text extractor for SignalScout.

Turns raw SEC filing HTML stored in data/raw/ into clean, plain text suitable
for downstream NLP. Phase 2 scope is download -> clean text only; logical
section splitting (MD&A, risk factors, etc.) is deferred to Phase 3.
"""

import re
from pathlib import Path

from bs4 import BeautifulSoup

# Fixed-name tags that never contain readable filing content; removed before
# extraction. "xbrl" is the inline-XBRL container element.
NOISE_TAGS = ["script", "style", "head", "meta", "link", "noscript", "xbrl"]

# data/processed/ relative to the project root (this file lives in src/pipeline/).
PROCESSED_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"


def load_raw_filing(path):
    """Read a downloaded filing's HTML from disk into a string.

    Why: the extractor operates on raw HTML text, so this isolates file I/O
    (and encoding handling) from the parsing logic that follows.
    """
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def parse_html(html):
    """Parse an HTML string into a BeautifulSoup tree.

    Why: working with a parse tree (via the fast lxml backend) lets us target
    and remove unwanted nodes precisely instead of using brittle regexes.
    """
    return BeautifulSoup(html, "lxml")


def strip_noise(soup):
    """Remove non-content nodes from a parsed HTML tree, in place.

    Why: scripts, styles, metadata, and inline-XBRL (iXBRL) tags add no
    readable value and would pollute the extracted text, so we drop them
    before pulling text out. iXBRL tags in particular hide context metadata
    (CIKs, dates, security identifiers) that otherwise leaks into the output.
    """
    # Fixed-name noise tags (incl. the <xbrl> container).
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    # iXBRL tags are an open-ended family (ix:header, ix:nonNumeric,
    # ix:nonFraction, ...), so we match the "ix:" name prefix rather than
    # enumerate them in NOISE_TAGS. decompose() drops each tag and its
    # contents; that also removes the machine-readable values they wrap, which
    # is acceptable because the readable narrative lives in plain HTML / the
    # EX-99.1 exhibit, while these tags were the source of the metadata noise.
    for tag in soup.find_all(lambda t: t.name and t.name.lower().startswith("ix:")):
        if not tag.decomposed:
            tag.decompose()
    return soup


def extract_text(soup):
    """Pull visible text out of a cleaned HTML tree.

    Why: downstream NLP needs plain prose, not markup, so we flatten the tree
    to text using newlines as separators to preserve coarse structure.
    """
    return soup.get_text(separator="\n")


def normalize_whitespace(text):
    """Collapse redundant whitespace into clean, readable text.

    Why: filing HTML produces ragged spacing and blank lines; normalizing it
    yields consistent input for tokenizers and keeps stored files compact.
    """
    # Collapse runs of spaces/tabs, then trim each line and drop blank lines.
    text = re.sub(r"[ \t]+", " ", text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _looks_like_filename(line):
    """True if the line is a bare filename like 'a8-kex991….htm'.

    Why: filenames in the SEC header table contain letters and can exceed 10
    chars, so they would otherwise pass the content check; we exclude them
    explicitly.
    """
    return bool(
        re.match(
            r"^\S+\.(htm|html|txt|xml|xsd|json|jpg|png|gif|css|js|zip)$",
            line,
            re.IGNORECASE,
        )
    )


def trim_header(text):
    """Strip the SEC viewer document-header table from the top of the text.

    Why: processed filings begin with a short header table (e.g. "EX-99.1", a
    filename, "Document", "Exhibit 99.1") that is not part of the press release
    and would skew downstream NLP. We drop leading lines until the first that
    looks like real prose: it has letters, is longer than 10 characters, is
    neither purely uppercase nor a bare filename, and is not an "Exhibit
    <number>" boilerplate label. If no such line is found, the text is returned
    unchanged.
    """
    lines = text.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if (
            len(stripped) > 10
            and any(c.isalpha() for c in stripped)
            and not stripped.isupper()
            and not _looks_like_filename(stripped)
            and not re.match(r"exhibit\s+\d", stripped, re.IGNORECASE)
        ):
            return "\n".join(lines[i:])
    return text


def clean_filing(path):
    """Convert one raw filing file into clean plain text.

    Why: this orchestrator chains load -> parse -> strip -> extract ->
    normalize -> trim_header so callers get finished text from a single call.
    """
    html = load_raw_filing(path)
    soup = parse_html(html)
    strip_noise(soup)
    text = extract_text(soup)
    text = normalize_whitespace(text)
    return trim_header(text)


def save_processed_text(text, dest_path):
    """Write cleaned filing text to data/processed/.

    Why: persisting the cleaned output lets later pipeline stages consume text
    directly without re-parsing HTML each time.
    """
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(text, encoding="utf-8")
    return dest_path
