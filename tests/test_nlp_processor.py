"""Tests for src/pipeline/nlp_processor.py.

These tests stay offline and fast: the load_finbert/load_bart/load_embedder
singletons are monkeypatched to return lightweight fakes, so no HuggingFace
weights are downloaded or run. We assert on return shapes and contracts, not
model accuracy.
"""

import numpy as np
import torch

from src.pipeline import nlp_processor


def _fake_finbert(texts, truncation=True):
    """Stand-in for the FinBERT pipeline: one sentiment dict per input."""
    return [{"label": "positive", "score": 0.9} for _ in texts]


def _fake_bart(texts, candidate_labels=None, truncation=True):
    """Stand-in for the BART zero-shot pipeline.

    Returns labels in the supplied order (so labels[0] is always one of the
    candidate categories) with descending scores, one result per input text.
    """
    labels = list(candidate_labels)
    scores = [round(1.0 - 0.1 * i, 4) for i in range(len(labels))]
    return [{"labels": labels, "scores": scores} for _ in texts]


class _FakeEmbedder:
    """Stand-in for SentenceTransformer: encode() returns a NumPy matrix."""

    def encode(self, texts):
        return np.zeros((len(texts), 8), dtype="float32")


def test_classify_sentiment_returns_label_score_per_text(monkeypatch):
    """classify_sentiment returns one {label, score} dict per input text.

    Why: downstream code zips these results with the source texts, so the
    count and key contract must hold exactly.
    """
    monkeypatch.setattr(nlp_processor, "load_finbert", lambda: _fake_finbert)

    texts = ["revenue rose", "guidance cut", "margins flat"]
    results = nlp_processor.classify_sentiment(texts)

    assert isinstance(results, list)
    assert len(results) == len(texts)
    for r in results:
        assert set(r) >= {"label", "score"}
        assert isinstance(r["label"], str)
        assert isinstance(r["score"], float)


def test_classify_risk_returns_category_label_per_text(monkeypatch):
    """classify_risk returns one {label, score} dict per text, label in categories.

    Why: the assigned risk label must be one of the supplied categories, never
    an arbitrary string, so callers can rely on a closed label set.
    """
    monkeypatch.setattr(nlp_processor, "load_bart", lambda: _fake_bart)

    texts = ["strong demand", "input costs rising"]
    categories = ["revenue growth", "macro risk", "supply chain", "competition"]
    results = nlp_processor.classify_risk(texts, categories)

    assert isinstance(results, list)
    assert len(results) == len(texts)
    for r in results:
        assert set(r) >= {"label", "score"}
        assert r["label"] in categories
        assert isinstance(r["score"], float)


def test_generate_embeddings_returns_list_of_float_lists(monkeypatch):
    """generate_embeddings returns a list of float vectors, one per input.

    Why: Phase 4 stores these in a vector DB, so they must be plain
    JSON-serializable Python lists of floats (not NumPy types) and match the
    input count.
    """
    monkeypatch.setattr(nlp_processor, "load_embedder", lambda: _FakeEmbedder())

    texts = ["alpha", "beta", "gamma"]
    embeddings = nlp_processor.generate_embeddings(texts)

    assert isinstance(embeddings, list)
    assert len(embeddings) == len(texts)
    for vec in embeddings:
        assert isinstance(vec, list)
        assert all(isinstance(x, float) for x in vec)


def test_get_device_returns_only_mps_or_cpu():
    """get_device returns exactly "mps" or "cpu", never anything else.

    Why: the value is passed straight to model loaders, so an unexpected
    string would break device placement.
    """
    assert nlp_processor.get_device() in {"mps", "cpu"}


def test_get_device_both_branches(monkeypatch):
    """get_device maps MPS-available to "mps" and otherwise to "cpu".

    Why: pinning both branches makes the helper deterministic regardless of
    the machine the tests run on.
    """
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert nlp_processor.get_device() == "mps"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert nlp_processor.get_device() == "cpu"


def test_process_filing_returns_structured_paragraph_dicts(tmp_path, monkeypatch):
    """process_filing returns one structured dict per paragraph.

    Why: this is the Phase 3 entry point feeding Phase 4, so its output
    contract (count + keys + embedding type) must be locked. We patch the
    three NLP functions directly so no models load.
    """
    monkeypatch.setattr(
        nlp_processor,
        "classify_sentiment",
        lambda texts: [{"label": "positive", "score": 0.9} for _ in texts],
    )
    monkeypatch.setattr(
        nlp_processor,
        "classify_risk",
        lambda texts, categories: [
            {"label": categories[0], "score": 0.8} for _ in texts
        ],
    )
    monkeypatch.setattr(
        nlp_processor,
        "generate_embeddings",
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts],
    )

    txt = tmp_path / "filing.txt"
    txt.write_text(
        "revenue rose\nmargins improved\nguidance raised\n", encoding="utf-8"
    )

    results = nlp_processor.process_filing(txt)

    assert isinstance(results, list)
    assert len(results) == 3
    for r in results:
        assert set(r) == {"text", "sentiment", "risk", "embedding"}
        assert isinstance(r["embedding"], list)
        assert all(isinstance(x, float) for x in r["embedding"])
