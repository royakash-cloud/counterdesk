"""Embed SOP chunks and rank them against a question."""
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from counterdesk.knowledge import load_sop, prepare_embedding_texts, split_sop

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it."""
    return SentenceTransformer(MODEL_NAME)


def embed(texts: list[str]) -> np.ndarray:
    """Return one length-1 (normalised) vector per text."""
    return get_model().encode(texts, normalize_embeddings=True, convert_to_numpy=True)


@lru_cache(maxsize=1)
def build_index() -> tuple[list[dict], np.ndarray]:
    """Split the SOPs and embed every chunk once."""
    chunks = split_sop(load_sop())
    vectors = embed(prepare_embedding_texts(chunks))
    return chunks, vectors


def rank_chunks(query: str, top_k: int = 3) -> list[tuple[str, float]]:
    """Return the top_k chunk ids with their cosine similarity."""
    chunks, vectors = build_index()
    q = embed([query])[0]
    scores = vectors @ q  # dot product = cosine, because all vectors have length 1
    best = np.argsort(-scores)[:top_k]
    return [(chunks[i]["id"], round(float(scores[i]), 3)) for i in best]