"""Embed SOP chunks and rank them against a question."""
import os
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from counterdesk.knowledge import load_sop, prepare_embedding_texts, split_sop

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


CACHE_DIR = os.getenv("COUNTERDESK_MODEL_CACHE")  # Milestone 12: Docker bakes the model files into the image


@lru_cache(maxsize=1)
def get_model() -> TextEmbedding:
    """Load the embedding model once and reuse it. Milestone 12: the same MiniLM model through ONNX
    (fastembed) instead of torch, so the app fits a 512 MB host; checked by scripts/compare_embedders.py."""
    return TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_DIR)


def embed(texts: list[str]) -> np.ndarray:
    """Return one length-1 (normalised) vector per text."""
    vectors = np.asarray(list(get_model().embed(list(texts))), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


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