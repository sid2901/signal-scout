"""Token-based text chunker for SignalScout.

Splits cleaned filing text into overlapping, fixed-size token chunks for
embedding and retrieval. Chunk size defaults to 230 tokens -- a safety buffer
under the all-MiniLM-L6-v2 embedder's 256 WordPiece-token limit, since tiktoken
(cl100k_base) and MiniLM's tokenizer count tokens differently.
"""

from pathlib import Path

import tiktoken

ENCODING_NAME = "cl100k_base"

# Cached tiktoken encoder; populated on first get_encoder() call.
_encoder = None


def get_encoder():
    """Load and cache the tiktoken encoder as a module singleton.

    Why: building the encoder has a small one-time cost, so we reuse a single
    instance across every count/chunk call instead of rebuilding it each time.
    """
    global _encoder
    if _encoder is None:
        _encoder = tiktoken.get_encoding(ENCODING_NAME)
    return _encoder


def count_tokens(text):
    """Return the number of tokens in a string.

    Why: chunking and downstream model limits are measured in tokens, not
    characters, so we count with the same encoder used to split the text.
    """
    return len(get_encoder().encode(text))


def chunk_text(text, max_tokens=230, overlap=50):
    """Split text into overlapping chunks of at most max_tokens tokens.

    Returns a list of chunk strings. Consecutive chunks share `overlap` tokens
    so context that spans a boundary is not lost at retrieval time.

    Why: the embedder truncates input beyond its token limit, so we cap each
    chunk's size; the overlap preserves continuity across chunk boundaries.
    """
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")

    encoder = get_encoder()
    token_ids = encoder.encode(text)
    if not token_ids:
        return []

    stride = max_tokens - overlap
    chunks = []
    for start in range(0, len(token_ids), stride):
        window = token_ids[start : start + max_tokens]
        chunks.append(encoder.decode(window))
        # Stop once this window reaches the end, so we don't emit a trailing
        # chunk that is fully contained in the previous one.
        if start + max_tokens >= len(token_ids):
            break
    return chunks


def chunk_filing(text_path, max_tokens=230, overlap=50):
    """Read a processed .txt file and chunk its full text.

    Treats the entire document as one string (ignoring line breaks) so chunks
    are coherent token windows rather than per-line fragments.

    Why: this is the Phase 4 entry point that replaces the naive single-newline
    paragraph split with fixed-size token chunks ready for embedding.
    """
    text = Path(text_path).read_text(encoding="utf-8")
    return chunk_text(text, max_tokens=max_tokens, overlap=overlap)
