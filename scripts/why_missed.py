"""Diagnose a retrieval miss: where does the expected section rank, and why?

Shows the rewritten search question, then the rank and score of the expected section under dense,
BM25 and hybrid search, for the question as typed and as rewritten, plus each top 5.
Run:  uv run python scripts\\why_missed.py "Can I sell a strip that expires in two months?" "SOP-05 §3"
"""
import sys

from counterdesk.hybrid import _dense_all, bm25_search, hybrid_search, tokenize
from counterdesk.rewrite import rewrite_for_search

DEPTH = 55  # every chunk, so a rank is always found


def rank_of(results: list[dict], target: str):
    for i, r in enumerate(results, start=1):
        if r["id"] == target:
            return i, r
    return None, None


def dense_search(query: str, top_k: int) -> list[dict]:
    hits = sorted(_dense_all(query).values(), key=lambda h: h["score"], reverse=True)
    return hits[:top_k]


def main():
    if len(sys.argv) != 3:
        sys.exit('Usage: why_missed.py "<question>" "<expected id, e.g. SOP-05 §3>"')
    question, target = sys.argv[1], sys.argv[2]
    rewritten, _ = rewrite_for_search(question)
    print(f"QUESTION:  {question}\nREWRITTEN: {rewritten}\nEXPECTED:  {target}\n")

    for label, query in (("as typed", question), ("rewritten", rewritten)):
        print(f"--- {label}   (BM25 words: {tokenize(query)})")
        for name, fn in (("dense", dense_search), ("bm25", bm25_search), ("hybrid", hybrid_search)):
            results = fn(query, top_k=DEPTH)
            rank, hit = rank_of(results, target)
            score = "" if hit is None else (f"cosine {hit.get('dense_score', hit['score']):.3f}" if name != "bm25"
                                            else f"bm25 {hit['bm25_score']:.3f}")
            top5 = ", ".join(r["id"] for r in results[:5])
            print(f"  {name:<7} rank {rank if rank else '-':>3}  {score:<14}  top 5: {top5}")
        print()


if __name__ == "__main__":
    main()