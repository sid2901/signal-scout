"""Tests for src/pipeline/chunker.py.

These tests construct strings directly (no files) and assert on token-level
behaviour using the same tiktoken encoder the chunker uses. The sample text is
ordinary repeated English, which round-trips cleanly through tiktoken, so the
token-boundary assertions below are stable.
"""

import pytest

from src.pipeline import chunker
from src.pipeline.chunker import chunk_text, get_encoder

LONG_TEXT = "The company reported strong revenue growth this quarter. " * 50


def test_chunk_text_respects_max_tokens():
    """No chunk exceeds max_tokens.

    Why: chunks larger than the embedder's limit would be silently truncated,
    so the size cap is the core guarantee of the chunker.
    """
    max_tokens = 50
    chunks = chunk_text(LONG_TEXT, max_tokens=max_tokens, overlap=10)
    assert len(chunks) > 1  # sanity: the sample is long enough to split
    for chunk in chunks:
        assert chunker.count_tokens(chunk) <= max_tokens


def test_consecutive_chunks_overlap():
    """Consecutive chunks share `overlap` tokens at the boundary.

    Why: the overlap is what preserves context spanning a chunk boundary, so
    the tail of chunk N must equal the head of chunk N+1.
    """
    max_tokens, overlap = 50, 10
    chunks = chunk_text(LONG_TEXT, max_tokens=max_tokens, overlap=overlap)
    encoder = get_encoder()

    assert len(chunks) >= 2
    for n in range(len(chunks) - 1):
        tail = encoder.encode(chunks[n])[-overlap:]
        head = encoder.encode(chunks[n + 1])[:overlap]
        assert tail == head


def test_overlap_not_less_than_max_tokens_raises():
    """overlap >= max_tokens raises ValueError.

    Why: a non-positive stride would never advance the window, so this
    misconfiguration must fail loudly rather than loop forever.
    """
    with pytest.raises(ValueError):
        chunk_text("any text here", max_tokens=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("any text here", max_tokens=10, overlap=20)


def test_empty_string_returns_empty_list():
    """Empty input returns an empty list (no chunks).

    Why: there is nothing to embed, so callers should get an empty result
    rather than a chunk wrapping an empty string.
    """
    assert chunk_text("") == []


def test_short_text_returns_single_chunk():
    """Text shorter than max_tokens yields exactly one chunk.

    Why: small inputs should be returned whole, neither padded nor split.
    """
    short = "Short earnings note."
    assert chunker.count_tokens(short) < 230  # precondition for this test
    chunks = chunk_text(short, max_tokens=230, overlap=50)
    assert len(chunks) == 1
