"""Milestone 7b: retrieval-only check on the failure-lab questions (no LLM calls).

Uses the rewritten search queries saved by the latest failure-lab run, so the comparison is
retrieval alone: for each question, how many of its needed topics land in the top 3?
Run:  uv run python scripts\\check_topic_coverage.py [path\\to\\failure_lab_<date>_<label>.json]
"""
import json
import sys

from counterdesk.hybrid import hybrid_search, mmr_search
from counterdesk.knowledge import PROJECT_ROOT

RETRIEVERS = {"hybrid": hybrid_search, "mmr": mmr_search}


def latest_run():
    runs = sorted((PROJECT_ROOT / "evals" / "results").glob("failure_lab_*.json"))
    if not runs:
        sys.exit("No failure-lab results found. Run evals\\failure_lab.py first.")
    return runs[-1]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else latest_run()
    rows = json.loads(open(path, encoding="utf-8").read())
    print(f"Queries from: {path}\n")
    totals = {name: 0 for name in RETRIEVERS}
    needed = 0
    for r in rows:
        if not r["need"]:
            continue
        needed += len(r["need"])
        line = f"{r['id']} [{r['kind']}] needs {len(r['need'])}:"
        for name, fn in RETRIEVERS.items():
            top = [h["id"] for h in fn(r["search_query"], top_k=3)]
            covered = sum(1 for group in r["need"] if any(c in top for c in group))
            totals[name] += covered
            line += f"   {name} {covered}/{len(r['need'])} {top}"
        print(line)
    print("\nTopics covered in top 3: " + ", ".join(f"{k} {v}/{needed}" for k, v in totals.items()))


if __name__ == "__main__":
    main()