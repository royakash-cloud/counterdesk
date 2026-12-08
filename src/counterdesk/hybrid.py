"""Milestone 7b: keyword search (BM25) and hybrid search (dense + BM25, Reciprocal Rank Fusion).

Every result dict has the same keys as vectorstore.search() (id, score, text, metadata fields) plus:
  dense_score  cosine similarity from the embedding search (the relevance gate still uses this)
  bm25_score   keyword score
  score        the score this retriever ranked by (cosine, BM25 or RRF)
  dense_top1   the best cosine score over ALL chunks for this query - the relevance gate uses this,
               so the 0.25 threshold keeps the meaning it was set with in Milestone 3b
"""
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from counterdesk.knowledge import load_sop, prepare_embedding_texts, split_sop
from counterdesk.retrieval import embed
from counterdesk.vectorstore import search

RRF_K = 60        # standard constant: score = sum of 1 / (60 + rank)
FUSE_DEPTH = 10   # take the top 10 from each list before fusing
MMR_LAMBDA = 0.7  # 1.0 = pure relevance, 0.0 = pure diversity
MMR_POOL = 10     # MMR picks from the hybrid top 10

# Metadata categories (Milestone 7b). SOP-08 (hand-over triggers) applies to every category.
SOP_CATEGORY = {
    "SOP-01": "dispensing", "SOP-03": "dispensing", "SOP-07": "dispensing",
    "SOP-02": "controlled",
    "SOP-04": "cold_chain",
    "SOP-05": "stock", "SOP-09": "stock",
    "SOP-06": "customer", "SOP-10": "customer",
    "SOP-08": "all",
}


def in_categories(chunk_id: str, categories: set[str] | None) -> bool:
    if not categories:
        return True
    cat = SOP_CATEGORY.get(chunk_id.split()[0], "all")
    return cat == "all" or cat in categories


STOPWORDS = set("""a an the is are was were be been do does did can could should would will shall may might
must i we you he she it they me us him her them my our your their this that these those what which who whom
when where why how if then than so to of in on at by for with from as and or but not no into about after
before during there here any some all just only also very ki""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers; "§3" becomes "sec3" so section numbers stay distinctive."""
    text = text.lower().replace("§", " sec")
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOPWORDS]


@lru_cache(maxsize=1)
def _index():
    chunks = split_sop(load_sop())
    texts = prepare_embedding_texts(chunks)  # same "SOP-id title | §n title" header the embeddings use
    return chunks, BM25Okapi([tokenize(t) for t in texts])


def _dense_all(query: str) -> dict[str, dict]:
    """Cosine score for every chunk (55 chunks, so asking Chroma for all of them is cheap)."""
    chunks, _ = _index()
    return {h["id"]: h for h in search(query, top_k=len(chunks))}


def _result(chunk: dict, dense_hit: dict | None, bm25_score: float, score: float, dense_top1: float) -> dict:
    base = dense_hit or {"id": chunk["id"], "text": chunk["text"],
                         **{k: chunk[k] for k in ("sop_id", "sop_title", "sop_status", "section", "title")}}
    return {**base, "dense_score": dense_hit["score"] if dense_hit else 0.0,
            "bm25_score": round(float(bm25_score), 3), "score": round(float(score), 4),
            "dense_top1": dense_top1}


def _top1(dense: dict[str, dict]) -> float:
    return max((h["score"] for h in dense.values()), default=0.0)


def bm25_search(query: str, top_k: int = 3) -> list[dict]:
    chunks, bm25 = _index()
    scores = bm25.get_scores(tokenize(query))
    dense = _dense_all(query)
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:top_k]
    top1 = _top1(dense)
    return [_result(chunks[i], dense.get(chunks[i]["id"]), scores[i], scores[i], top1) for i in order]


def hybrid_search(query: str, top_k: int = 3, depth: int = FUSE_DEPTH, k: int = RRF_K,
                  categories: set[str] | None = None) -> list[dict]:
    """Fuse the dense top-`depth` and the BM25 top-`depth` by rank: score = sum 1 / (k + rank).
    categories: optional metadata filter (SOP_CATEGORY values); SOP-08 is always kept."""
    chunks, bm25 = _index()
    by_id = {c["id"]: c for c in chunks}
    bm25_scores = dict(zip((c["id"] for c in chunks), bm25.get_scores(tokenize(query))))
    dense = _dense_all(query)
    top1 = _top1(dense)  # before filtering: the relevance gate always looks at all chunks

    allowed = {cid for cid in by_id if in_categories(cid, categories)}
    dense_rank = sorted((cid for cid in dense if cid in allowed),
                        key=lambda cid: dense[cid]["score"], reverse=True)[:depth]
    # Only chunks that share at least one keyword: with zero scores the BM25 "ranking" is just noise.
    matched = [cid for cid, sc in bm25_scores.items() if sc > 0 and cid in allowed]
    bm25_rank = sorted(matched, key=bm25_scores.get, reverse=True)[:depth]
    fused: dict[str, float] = {}
    for ranking in (dense_rank, bm25_rank):
        for rank, cid in enumerate(ranking, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)

    order = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [_result(by_id[cid], dense.get(cid), bm25_scores[cid], fused[cid], top1) for cid in order]


@lru_cache(maxsize=1)
def _chunk_vectors():
    """Normalised embeddings of every chunk, in _index() order (for chunk-to-chunk similarity)."""
    chunks, _ = _index()
    return embed(prepare_embedding_texts(chunks))


def mmr_search(query: str, top_k: int = 3, pool_size: int = MMR_POOL, lam: float = MMR_LAMBDA) -> list[dict]:
    """Maximal Marginal Relevance over the hybrid pool: each pick maximises
    lam * relevance - (1 - lam) * (highest similarity to a chunk already picked),
    so the top 3 are relevant but not near-copies of the same rule (two-topic questions)."""
    pool = hybrid_search(query, top_k=max(pool_size, top_k))
    if not pool:
        return []
    chunks, _ = _index()
    pos = {c["id"]: i for i, c in enumerate(chunks)}
    vecs = _chunk_vectors()
    best = max(h["score"] for h in pool)
    relevance = {h["id"]: h["score"] / best for h in pool}  # fused score scaled to 0..1

    selected: list[dict] = []
    remaining = list(pool)
    while remaining and len(selected) < top_k:
        def mmr_value(h):
            overlap = max((float(vecs[pos[h["id"]]] @ vecs[pos[s["id"]]]) for s in selected), default=0.0)
            return lam * relevance[h["id"]] - (1 - lam) * overlap
        pick = max(remaining, key=mmr_value)
        selected.append(pick)
        remaining.remove(pick)
    return selected