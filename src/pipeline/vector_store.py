"""Qdrant vector store for SignalScout.

Manages the collection that holds embedded earnings-filing chunks together with
their sentiment/risk metadata, and provides semantic search over them. Chunks
are embedded with MiniLM (384-dim) and scored with FinBERT/BART at insert time
so every stored point carries both its vector and its NLP signals.
"""

import hashlib

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from src.pipeline.chunker import chunk_filing
from src.pipeline.nlp_processor import (
    RISK_CATEGORIES,
    classify_risk,
    classify_sentiment,
    generate_embeddings,
)

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333

# Cached client singleton; populated on first get_client() call.
_client = None


def get_client():
    """Return a cached QdrantClient pointed at the local Qdrant instance.

    Why: the client opens a connection, so we reuse a single instance across
    all calls rather than reconnecting on every operation.
    """
    global _client
    if _client is None:
        _client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    return _client


def create_collection(name, vector_size=384):
    """Create the named collection if it does not already exist.

    Uses cosine distance, which suits the normalised MiniLM embeddings. Returns
    True if a collection was created, False if it already existed.

    Why: create-if-missing is idempotent and safe to call on every run; it
    never wipes existing vectors the way a recreate would.
    """
    client = get_client()
    if client.collection_exists(name):
        return False
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    return True


def insert_chunks(collection_name, chunks, ticker, filing_date, source_file):
    """Embed, score, and upsert a filing's chunks into Qdrant.

    For the supplied chunks, runs sentiment, zero-shot risk, and embeddings,
    then upserts one point per chunk (point ID = collision-safe 64-bit hash of
    ticker + filing_date + chunk_index) carrying the full
    payload: text, sentiment_label/score, risk_label/score, source_file,
    ticker, filing_date, chunk_index. Returns the number of points upserted.

    Why: storing the NLP signals alongside the vector lets the brief-generation
    stage filter and cite chunks without re-running the models at query time.
    The models are called once over the whole list (batched), not per chunk.
    """
    if not chunks:
        return 0

    sentiments = classify_sentiment(chunks)
    risks = classify_risk(chunks, RISK_CATEGORIES)
    embeddings = generate_embeddings(chunks)

    points = []
    for index, (chunk, sentiment, risk, embedding) in enumerate(
        zip(chunks, sentiments, risks, embeddings)
    ):
        # Collision-safe 64-bit point ID derived from the filing identity plus
        # the chunk index, so chunks from different filings never share an ID
        # (using a bare index would overwrite across filings).
        key = f"{ticker}_{filing_date}_{index}"
        point_id = int(hashlib.md5(key.encode()).hexdigest()[:16], 16)
        points.append(
            PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "text": chunk,
                    "sentiment_label": sentiment["label"],
                    "sentiment_score": sentiment["score"],
                    "risk_label": risk["label"],
                    "risk_score": risk["score"],
                    "source_file": source_file,
                    "ticker": ticker,
                    "filing_date": filing_date,
                    "chunk_index": index,
                },
            )
        )

    get_client().upsert(collection_name=collection_name, points=points)
    return len(points)


def _build_filing_filter(ticker=None, filing_date=None):
    """Build a Qdrant filter that scopes a search to one filing.

    Returns a Filter matching the given ticker and/or filing_date, or None when
    neither is supplied (an unscoped, collection-wide search).

    Why: a collection can hold chunks from many filings, so brief generation
    must restrict retrieval to the target filing or it would cite text from
    unrelated companies/dates.
    """
    conditions = []
    if ticker is not None:
        conditions.append(FieldCondition(key="ticker", match=MatchValue(value=ticker)))
    if filing_date is not None:
        conditions.append(
            FieldCondition(key="filing_date", match=MatchValue(value=filing_date))
        )
    if not conditions:
        return None
    return Filter(must=conditions)


def search(collection_name, query, top_k=5, ticker=None, filing_date=None):
    """Semantically search the collection for chunks matching a query.

    Embeds the query with MiniLM and returns the top_k matches as dicts:
    {score, text, ticker, filing_date, sentiment_label, risk_label,
    chunk_index}. When ticker and/or filing_date are given, results are
    restricted to that filing.

    Why: this is the retrieval entry point for the RAG pipeline; it returns
    just the fields the brief-generation stage needs, not the raw vectors, and
    the optional scoping keeps a brief grounded in a single filing.
    """
    query_vector = generate_embeddings([query])[0]
    response = get_client().query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        query_filter=_build_filing_filter(ticker, filing_date),
    )
    results = []
    for point in response.points:
        payload = point.payload
        results.append(
            {
                "score": point.score,
                "text": payload["text"],
                "ticker": payload["ticker"],
                "filing_date": payload["filing_date"],
                "sentiment_label": payload["sentiment_label"],
                "risk_label": payload["risk_label"],
                "chunk_index": payload["chunk_index"],
            }
        )
    return results


def index_filing(collection_name, text_path, ticker, filing_date):
    """Chunk a processed filing and insert all its chunks into Qdrant.

    Why: ties chunk_filing and insert_chunks into one call so an entire filing
    can be indexed from its .txt path in a single step.
    """
    chunks = chunk_filing(text_path)
    return insert_chunks(
        collection_name,
        chunks,
        ticker=ticker,
        filing_date=filing_date,
        source_file=str(text_path),
    )
