"""HuggingFace NLP processing for SignalScout.

Loads the project's three HuggingFace models (FinBERT for financial sentiment,
BART-MNLI for zero-shot risk classification, MiniLM for embeddings) and exposes
small functions to run them over lists of text.

Models are loaded lazily and cached as module-level singletons: the first call
to a load_*() function builds the model on the detected device, and every later
call returns that same instance. This avoids re-downloading/re-initialising
hundreds of MB of weights on every classify_*/generate_embeddings call.
"""

from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from transformers import pipeline

FINBERT_MODEL = "ProsusAI/finbert"
BART_MODEL = "facebook/bart-large-mnli"
EMBEDDER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Fixed risk taxonomy applied to every paragraph in process_filing().
RISK_CATEGORIES = [
    "revenue growth",
    "macro risk",
    "supply chain",
    "competition",
    "regulatory",
    "guidance",
]

# Cached singletons; populated on first load_*() call (see module docstring).
_finbert = None
_bart = None
_embedder = None


def get_device():
    """Return the best available torch device name: "mps" or "cpu".

    Why: this project runs on Apple Silicon, where the Metal (MPS) backend
    gives GPU acceleration; we fall back to CPU on machines without it so the
    same code runs anywhere.
    """
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_finbert():
    """Load (and cache) ProsusAI/finbert as a sentiment-analysis pipeline.

    Why: FinBERT is tuned for financial text, so it scores earnings-language
    sentiment far better than a general model. Cached as a singleton so the
    weights load only once per process.
    """
    global _finbert
    if _finbert is None:
        _finbert = pipeline(
            "sentiment-analysis", model=FINBERT_MODEL, device=get_device()
        )
    return _finbert


def load_bart():
    """Load (and cache) facebook/bart-large-mnli as a zero-shot pipeline.

    Why: zero-shot classification lets us score arbitrary risk categories
    without training a custom model. Cached as a singleton so the weights load
    only once per process.
    """
    global _bart
    if _bart is None:
        _bart = pipeline(
            "zero-shot-classification", model=BART_MODEL, device=get_device()
        )
    return _bart


def load_embedder():
    """Load (and cache) the MiniLM SentenceTransformer embedding model.

    Why: MiniLM produces compact 384-dim sentence embeddings that feed the
    Phase 4 vector store. Cached as a singleton so the model loads only once
    per process.
    """
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDER_MODEL, device=get_device())
    return _embedder


def _top_prediction(result):
    """Normalise one text-classification result to a {label, score} dict.

    Why: the pipeline may return either a single dict or a ranked list of
    dicts per input depending on configuration; this collapses both to the
    top prediction with a plain Python float score.
    """
    if isinstance(result, list):
        result = result[0]
    return {"label": result["label"], "score": float(result["score"])}


def classify_sentiment(texts):
    """Score the financial sentiment of each text with FinBERT.

    Returns one {"label", "score"} dict per input text, in order.

    Why: sentiment is a core signal in earnings briefs. truncation=True is a
    Phase 3 simplification that caps each text at the model's ~512-token limit;
    Phase 4 will chunk text into ~500-token pieces before calling this, so
    truncation will rarely trigger in production.
    """
    finbert = load_finbert()
    results = finbert(list(texts), truncation=True)
    return [_top_prediction(r) for r in results]


def classify_risk(texts, categories):
    """Zero-shot classify each text against the given risk categories.

    Returns one {"label", "score"} dict per input text (the highest-scoring
    category), in order.

    Why: BART-MNLI lets us flag which risk theme each passage best matches
    without a bespoke classifier. truncation=True is a Phase 3 simplification
    that caps each text at the model's ~512-token limit; Phase 4 will chunk
    text into ~500-token pieces first, so truncation will rarely trigger in
    production.
    """
    bart = load_bart()
    results = bart(list(texts), candidate_labels=list(categories), truncation=True)
    if isinstance(results, dict):  # single-input edge case
        results = [results]
    return [
        {"label": r["labels"][0], "score": float(r["scores"][0])} for r in results
    ]


def generate_embeddings(texts):
    """Embed each text with MiniLM and return plain-Python vectors.

    Returns a list of embedding vectors (list[list[float]]).

    Why: embeddings power Phase 4 retrieval. We convert from NumPy at this
    module boundary so callers receive JSON-serializable Python types that drop
    straight into the vector store.
    """
    embedder = load_embedder()
    return embedder.encode(list(texts)).tolist()


def process_filing(text_path):
    """Run the full NLP stack over one processed filing, paragraph by paragraph.

    Reads the .txt at text_path, splits it into non-empty paragraphs (one per
    line, since clean_filing strips blank lines), scores each with sentiment +
    zero-shot risk, embeds each, and returns one dict per paragraph:
    {"text", "sentiment", "risk", "embedding"}.

    Why: this is the Phase 3 entry point that turns cleaned filing text into
    structured per-paragraph intelligence for the Phase 4 vector store.
    """
    text = Path(text_path).read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

    sentiments = classify_sentiment(paragraphs)
    risks = classify_risk(paragraphs, RISK_CATEGORIES)
    embeddings = generate_embeddings(paragraphs)

    return [
        {
            "text": para,
            "sentiment": sentiment,
            "risk": risk,
            "embedding": embedding,
        }
        for para, sentiment, risk, embedding in zip(
            paragraphs, sentiments, risks, embeddings
        )
    ]
