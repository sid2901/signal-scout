"""Tests for src/pipeline/text_extractor.py."""

from src.pipeline import text_extractor


def test_clean_filing_returns_nonempty_string_with_no_tags(tmp_path):
    """clean_filing should return non-empty plain text with no HTML tags.

    Why: downstream NLP needs prose, not markup, so the output must contain
    real content and be free of angle-bracket tags after cleaning.
    """
    html = (
        "<html><head><style>p{color:red}</style></head>"
        "<body><p>Net income   rose<b>sharply</b>.</p>"
        "<script>track()</script></body></html>"
    )
    raw_file = tmp_path / "sample.html"
    raw_file.write_text(html, encoding="utf-8")

    text = text_extractor.clean_filing(raw_file)

    assert isinstance(text, str)
    assert text.strip()                          # non-empty
    assert "<" not in text and ">" not in text   # no HTML tags
    assert "track()" not in text                 # noise stripped
    assert "Net income" in text                  # real content survives
