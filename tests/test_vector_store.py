"""Tests for src/pipeline/vector_store.py.

These tests stay offline: the Qdrant client is replaced with an in-memory fake
(via get_client) and the NLP functions are monkeypatched, so nothing connects
to Qdrant and no models load. We assert on call behaviour and return contracts.
"""

from src.pipeline import vector_store

REQUIRED_PAYLOAD_KEYS = {
    "text",
    "sentiment_label",
    "sentiment_score",
    "risk_label",
    "risk_score",
    "source_file",
    "ticker",
    "filing_date",
    "chunk_index",
}

SEARCH_KEYS = {
    "score",
    "text",
    "ticker",
    "filing_date",
    "sentiment_label",
    "risk_label",
    "chunk_index",
}


class _FakePoint:
    """Minimal stand-in for a Qdrant ScoredPoint."""

    def __init__(self, score, payload):
        self.score = score
        self.payload = payload


class _FakeResponse:
    """Minimal stand-in for a query_points response."""

    def __init__(self, points):
        self.points = points


class _FakeClient:
    """In-memory Qdrant client that records calls instead of hitting the DB."""

    def __init__(self, exists=False, query_response=None):
        self._exists = exists
        self._query_response = query_response
        self.created = []
        self.upserts = []
        self.query_filters = []

    def collection_exists(self, name):
        return self._exists

    def create_collection(self, collection_name, vectors_config):
        self.created.append((collection_name, vectors_config))

    def upsert(self, collection_name, points):
        self.upserts.append((collection_name, points))

    def query_points(self, collection_name, query, limit, query_filter=None):
        self.query_filters.append(query_filter)
        return self._query_response


def _patch_nlp(monkeypatch):
    """Replace the three NLP functions with deterministic offline fakes."""
    monkeypatch.setattr(
        vector_store,
        "classify_sentiment",
        lambda chunks: [{"label": "positive", "score": 0.9} for _ in chunks],
    )
    monkeypatch.setattr(
        vector_store,
        "classify_risk",
        lambda chunks, categories: [
            {"label": "revenue growth", "score": 0.8} for _ in chunks
        ],
    )
    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda chunks: [[0.1, 0.2, 0.3] for _ in chunks],
    )


def test_create_collection_returns_true_when_missing(monkeypatch):
    """create_collection creates and returns True when the collection is absent.

    Why: a fresh environment must auto-provision the collection exactly once.
    """
    fake = _FakeClient(exists=False)
    monkeypatch.setattr(vector_store, "get_client", lambda: fake)

    assert vector_store.create_collection("earnings") is True
    assert len(fake.created) == 1


def test_create_collection_returns_false_when_exists(monkeypatch):
    """create_collection returns False and does not recreate when it exists.

    Why: create-if-missing must never wipe an existing collection's data.
    """
    fake = _FakeClient(exists=True)
    monkeypatch.setattr(vector_store, "get_client", lambda: fake)

    assert vector_store.create_collection("earnings") is False
    assert fake.created == []


def test_insert_chunks_upserts_points_with_full_payload(monkeypatch):
    """insert_chunks upserts one point per chunk, each with the full payload.

    Why: the brief-generation stage relies on every stored point carrying its
    text plus the complete NLP/metadata payload.
    """
    fake = _FakeClient()
    monkeypatch.setattr(vector_store, "get_client", lambda: fake)
    _patch_nlp(monkeypatch)

    chunks = ["chunk a", "chunk b", "chunk c"]
    n = vector_store.insert_chunks(
        "earnings",
        chunks,
        ticker="AAPL",
        filing_date="2026-04-30",
        source_file="data/processed/AAPL.txt",
    )

    assert n == 3
    assert len(fake.upserts) == 1
    collection_name, points = fake.upserts[0]
    assert collection_name == "earnings"
    assert len(points) == 3
    for point in points:
        assert REQUIRED_PAYLOAD_KEYS <= set(point.payload)


def test_insert_chunks_empty_returns_zero_without_upsert(monkeypatch):
    """insert_chunks short-circuits on an empty chunk list.

    Why: with nothing to store, it must return 0 and never call upsert (or the
    models), avoiding an empty/invalid Qdrant request.
    """
    fake = _FakeClient()
    monkeypatch.setattr(vector_store, "get_client", lambda: fake)

    n = vector_store.insert_chunks(
        "earnings", [], ticker="AAPL", filing_date="2026-04-30", source_file="x.txt"
    )

    assert n == 0
    assert fake.upserts == []


def test_search_returns_dicts_with_expected_keys(monkeypatch):
    """search returns one dict per hit with exactly the expected keys.

    Why: the RAG layer consumes these dicts directly, so the key set is a
    contract callers depend on.
    """
    payload = {
        "text": "iPhone revenue grew",
        "ticker": "AAPL",
        "filing_date": "2026-04-30",
        "sentiment_label": "positive",
        "risk_label": "revenue growth",
        "sentiment_score": 0.9,
        "risk_score": 0.8,
        "source_file": "data/processed/AAPL.txt",
        "chunk_index": 0,
    }
    response = _FakeResponse([_FakePoint(0.71, payload), _FakePoint(0.52, payload)])
    fake = _FakeClient(query_response=response)
    monkeypatch.setattr(vector_store, "get_client", lambda: fake)
    monkeypatch.setattr(vector_store, "generate_embeddings", lambda texts: [[0.1, 0.2, 0.3]])

    results = vector_store.search("earnings", "iPhone revenue growth", top_k=2)

    assert isinstance(results, list)
    assert len(results) == 2
    for r in results:
        assert set(r) == SEARCH_KEYS


def test_search_without_scope_passes_no_filter(monkeypatch):
    """search with no ticker/filing_date sends no Qdrant filter.

    Why: an unscoped search must stay collection-wide, preserving the
    pre-Phase-6 behaviour for existing callers.
    """
    fake = _FakeClient(query_response=_FakeResponse([]))
    monkeypatch.setattr(vector_store, "get_client", lambda: fake)
    monkeypatch.setattr(vector_store, "generate_embeddings", lambda texts: [[0.1]])

    vector_store.search("earnings", "anything")

    assert fake.query_filters == [None]


def test_search_scoped_filters_on_ticker_and_filing_date(monkeypatch):
    """search with ticker + filing_date filters on both payload fields.

    Why: brief generation relies on this scoping so a brief never cites
    chunks from a different company or filing.
    """
    fake = _FakeClient(query_response=_FakeResponse([]))
    monkeypatch.setattr(vector_store, "get_client", lambda: fake)
    monkeypatch.setattr(vector_store, "generate_embeddings", lambda texts: [[0.1]])

    vector_store.search("earnings", "q", ticker="AAPL", filing_date="2026-04-30")

    (query_filter,) = fake.query_filters
    matched = {c.key: c.match.value for c in query_filter.must}
    assert matched == {"ticker": "AAPL", "filing_date": "2026-04-30"}
