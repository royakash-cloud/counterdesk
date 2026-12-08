"""Milestone 3b: retrieval golden-set evaluation.

Usage:
    uv run python evals\\eval_retrieval.py --label baseline
    uv run python evals\\eval_retrieval.py --label rewrite --rewrite   # rewrite each question first (LLM call)
    uv run python evals\\eval_retrieval.py --label bm25 --retriever bm25
    uv run python evals\\eval_retrieval.py --label hybrid --retriever hybrid [--rewrite]
    uv run python evals\\eval_retrieval.py --label rerank --retriever rerank [--rewrite]
    uv run python evals\\eval_retrieval.py --label mmr --retriever mmr [--rewrite]
    uv run python evals\\eval_retrieval.py --label oracle-filter --retriever hybrid --oracle-filter [--rewrite]

Golden file format (evals/retrieval_golden.json), a list of:
    {"id": "q01", "question": "...", "category": "normal", "expected": ["SOP-02 §3"]}
Categories: normal, bengali_english, exact_term, typo, off_topic.
Off-topic questions have "expected": [].
A question counts as a hit if ANY of its expected ids comes back.
Threshold evidence always uses the dense (cosine) score of the top result, because that is what the
relevance gate in the graph checks, whichever retriever ranked the results.
"""

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import date

from counterdesk.knowledge import PROJECT_ROOT, load_sop, split_sop
from counterdesk.vectorstore import search

EVALS_DIR = PROJECT_ROOT / "evals"
GOLDEN_PATH = EVALS_DIR / "retrieval_golden.json"
RESULTS_DIR = EVALS_DIR / "results"


def norm(chunk_id: str) -> str:
    """Compare ids without spaces, so 'SOP-05 §3' == 'SOP-05§3'."""
    return chunk_id.replace(" ", "").upper()


def load_golden(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_labels(golden, valid_ids):
    """Stop early if any expected id doesn't exist in the index."""
    valid = {norm(i) for i in valid_ids}
    problems = []
    seen = set()
    for q in golden:
        if q["id"] in seen:
            problems.append(f"{q['id']}: duplicate question id")
        seen.add(q["id"])
        for e in q["expected"]:
            if norm(e) not in valid:
                problems.append(f"{q['id']}: unknown chunk id {e!r}")
        if q["category"] == "off_topic" and q["expected"]:
            problems.append(f"{q['id']}: off_topic must have expected []")
        if q["category"] != "off_topic" and not q["expected"]:
            problems.append(f"{q['id']}: answerable question has no expected ids")
    return problems


def first_hit_rank(results, expected):
    """1-based rank of the first expected id in results, or None."""
    want = {norm(e) for e in expected}
    for rank, r in enumerate(results, start=1):
        if norm(r["id"]) in want:
            return rank
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="name for this run, e.g. baseline")
    parser.add_argument("--top-k", type=int, default=10, help="how deep to search for MRR")
    parser.add_argument("--golden", default=str(GOLDEN_PATH))
    parser.add_argument("--rewrite", action="store_true", help="rewrite each question with the LLM before searching")
    parser.add_argument("--retriever", choices=["dense", "bm25", "hybrid", "rerank", "mmr"], default="dense")
    parser.add_argument("--oracle-filter", action="store_true",
                        help="hybrid only: filter by the CORRECT category (from the expected SOP) - best case")
    args = parser.parse_args()
    if args.oracle_filter and args.retriever != "hybrid":
        sys.exit("--oracle-filter needs --retriever hybrid")
    if args.retriever == "bm25":
        from counterdesk.hybrid import bm25_search as retrieve
    elif args.retriever == "hybrid":
        from counterdesk.hybrid import hybrid_search as retrieve
    elif args.retriever == "rerank":
        from counterdesk.rerank import rerank_search as retrieve
    elif args.retriever == "mmr":
        from counterdesk.hybrid import mmr_search as retrieve
    else:
        retrieve = search
    if args.rewrite:
        from counterdesk.rewrite import rewrite_for_search

    golden = load_golden(args.golden)
    valid_ids = [c["id"] for c in split_sop(load_sop())]
    problems = check_labels(golden, valid_ids)
    if problems:
        print("Label problems, fix these first:")
        for p in problems:
            print("  -", p)
        sys.exit(1)

    retrieve("warm-up question", top_k=3)  # load models first, so timings are per-query only
    rows = []
    rewrite_tokens = 0
    timings_ms = []
    for q in golden:
        query = q["question"]
        if args.rewrite:
            query, used = rewrite_for_search(q["question"])
            rewrite_tokens += used
            time.sleep(1)  # stay under the free-tier tokens-per-minute limit
        kwargs = {}
        if args.oracle_filter and q["expected"]:
            from counterdesk.hybrid import SOP_CATEGORY
            kwargs["categories"] = {SOP_CATEGORY.get(e.split()[0], "all") for e in q["expected"]}
        start = time.perf_counter()
        results = retrieve(query, top_k=args.top_k, **kwargs)
        timings_ms.append((time.perf_counter() - start) * 1000)
        top = [{"id": r["id"], "score": round(float(r["score"]), 4),
                "dense_score": round(float(r.get("dense_score", r["score"])), 4)} for r in results]
        row = {
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "search_query": query,
            "expected": q["expected"],
            # Best cosine over ALL chunks (what the relevance gate checks). For hybrid/BM25 the rank-1 chunk
            # is not always the best-cosine chunk, so use dense_top1 when the retriever gives it.
            "top1_score": round(float(results[0].get("dense_top1", top[0]["dense_score"])), 4) if top else None,
            "top3": top[:3],
        }
        if q["expected"]:
            rank = first_hit_rank(results, q["expected"])
            row["rank"] = rank
            row["hit_score"] = top[rank - 1]["score"] if rank else None
        rows.append(row)

    answerable = [r for r in rows if r["expected"]]
    off_topic = [r for r in rows if not r["expected"]]
    n = len(answerable)

    def hit_at(rs, k):
        return sum(1 for r in rs if r["rank"] and r["rank"] <= k) / len(rs) if rs else 0.0

    mrr = sum(1 / r["rank"] for r in answerable if r["rank"]) / n if n else 0.0

    by_cat = defaultdict(list)
    for r in answerable:
        by_cat[r["category"]].append(r)
    cat_hit3 = {c: {"n": len(rs), "hit@3": round(hit_at(rs, 3), 3)} for c, rs in sorted(by_cat.items())}

    # Scores for picking a relevance threshold
    hit1_scores = [r["top1_score"] for r in answerable if r["rank"] == 1]
    off_scores = [r["top1_score"] for r in off_topic]
    threshold_info = {
        "lowest_top1_score_when_rank1_correct": min(hit1_scores) if hit1_scores else None,
        "highest_top1_score_off_topic": max(off_scores) if off_scores else None,
    }

    metrics = {
        "answerable": n,
        "off_topic": len(off_topic),
        "hit@1": round(hit_at(answerable, 1), 3),
        "hit@3": round(hit_at(answerable, 3), 3),
        "hit@5": round(hit_at(answerable, 5), 3),
        f"mrr@{args.top_k}": round(mrr, 3),
        "hit@3_by_category": cat_hit3,
        "threshold": threshold_info,
        "retrieval_ms_median": round(statistics.median(timings_ms), 1),
        "retrieval_ms_max": round(max(timings_ms), 1),
    }

    # ---- print ----
    print(f"\nRun: {args.label}   retriever: {args.retriever}{' + oracle filter' if args.oracle_filter else ''}   "
          f"rewrite: {args.rewrite}   "
          f"questions: {len(rows)} ({n} answerable, {len(off_topic)} off-topic)\n")
    print(f"{'id':<5} {'category':<16} {'rank':>4} {'top1':>6}  top-3 ids")
    for r in rows:
        rank = r.get("rank")
        mark = "-" if not r["expected"] else (str(rank) if rank else "MISS")
        ids = ", ".join(t["id"] for t in r["top3"])
        print(f"{r['id']:<5} {r['category']:<16} {mark:>4} {r['top1_score']:>6.3f}  {ids}")
        if r["search_query"] != r["question"]:
            print(f"{'':<27} searched: {r['search_query']}")

    misses = [r for r in answerable if not r["rank"] or r["rank"] > 3]
    if misses:
        print("\nNot in top 3:")
        for r in misses:
            where = f"rank {r['rank']}" if r["rank"] else f"not in top {args.top_k}"
            print(f"  {r['id']}  expected {r['expected']}  ({where})")
            print(f"       {r['question']}")

    print(f"\nhit@1 {metrics['hit@1']:.3f}   hit@3 {metrics['hit@3']:.3f}   hit@5 {metrics['hit@5']:.3f}   MRR@{args.top_k} {mrr:.3f}")
    print("hit@3 by category:")
    for c, v in cat_hit3.items():
        print(f"  {c:<16} {v['hit@3']:.3f}  (n={v['n']})")
    print("Threshold evidence:")
    print(f"  lowest top-1 score where rank 1 was correct: {threshold_info['lowest_top1_score_when_rank1_correct']}")
    print(f"  highest top-1 score on off-topic questions:  {threshold_info['highest_top1_score_off_topic']}")
    print("  off-topic top-1 scores:", ", ".join(f"{r['id']}={r['top1_score']:.3f}" for r in off_topic))
    print(f"Retrieval time per query: median {metrics['retrieval_ms_median']} ms, "
          f"max {metrics['retrieval_ms_max']} ms (models already loaded; rewrite not included)")
    if args.rewrite:
        print(f"Rewrite tokens: {rewrite_tokens} total, {rewrite_tokens / len(rows):.0f} per question")

    # ---- save ----
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"retrieval_{date.today().isoformat()}_{args.label}.json"
    payload = {
        "label": args.label,
        "date": date.today().isoformat(),
        "top_k": args.top_k,
        "retriever": args.retriever,
        "oracle_filter": args.oracle_filter,
        "rewrite": args.rewrite,
        "rewrite_tokens": rewrite_tokens,
        "golden_file": str(args.golden),
        "num_chunks": len(valid_ids),
        "metrics": metrics,
        "rows": rows,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()