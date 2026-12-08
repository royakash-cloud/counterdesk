"""Milestone 7b: cross-encoder reranking on top of hybrid search.

Hybrid search gives up to 20 candidates; a cross-encoder reads the question and each candidate
together and scores how well they match; the top_k by that score are kept.
The relevance gate still uses dense_top1 (cosine), never the reranker score (different scale).
"""
from functools import lru_cache

from sentence_transformers import CrossEncoder

from counterdesk.hybrid import hybrid_search
from counterdesk.knowledge import load_sop, prepare_embedding_texts, split_sop

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 20


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL)


@lru_cache(maxsize=1)
def _texts() -> dict[str, str]:
    """Chunk id -> the same "SOP-id title | §n title + text" the embeddings and BM25 use."""
    chunks = split_sop(load_sop())
    return dict(zip((c["id"] for c in chunks), prepare_embedding_texts(chunks)))


def rerank_search(query: str, top_k: int = 3, candidates: int = CANDIDATES) -> list[dict]:
    pool = hybrid_search(query, top_k=candidates)
    if not pool:
        return []
    texts = _texts()
    scores = get_reranker().predict([(query, texts[h["id"]]) for h in pool])
    for h, sc in zip(pool, scores):
        h["hybrid_score"] = h["score"]
        h["rerank_score"] = round(float(sc), 3)
        h["score"] = h["rerank_score"]
    pool.sort(key=lambda h: h["rerank_score"], reverse=True)
    return pool[:top_k]