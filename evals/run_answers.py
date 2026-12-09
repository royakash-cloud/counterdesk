"""Milestone 10, step 1: run CounterDesk on the answer golden set and save everything a judge needs.

Saves one record per question: the question as typed, the standalone search question, the retrieved
chunks (the contexts), the answer text, citations, status and the staff-facing reply. Judging happens
later from this file (evals/eval_answers.py), so answers are generated once and can be judged again.

Run:  uv run python evals\\run_answers.py --label baseline
      uv run python evals\\run_answers.py --label topk5 --top-k 5
"""
import argparse
import json
import time
from datetime import date

import counterdesk.graph as graph
from counterdesk.answer import ANSWER_MODEL
from counterdesk.knowledge import PROJECT_ROOT
from counterdesk.tracing import langfuse

EVALS = PROJECT_ROOT / "evals"
GOLDEN = EVALS / "answer_golden.json"
NOT_COVERED_TEXT = "Not covered in the SOPs."
PAUSE_SECONDS = 6  # about 900 tokens per question; stays under 8K tokens/minute on the free tier


def context_text(chunk: dict) -> str:
    return f"[{chunk['id']}] {chunk['sop_title']} | {chunk['title']}\n{chunk['text']}"


def response_text(state: dict) -> str | None:
    """What the judge scores: the answer itself (no hand-over block). None if no answer was produced."""
    if state["status"] in ("ok", "invalid_citation") and state["answer"]:
        return state["answer"]["answer"]
    if state["status"] == "not_covered":
        return NOT_COVERED_TEXT
    return None  # model_error, or a stock route


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--top-k", type=int, default=graph.TOP_K, help="chunks sent to the answer model")
    args = parser.parse_args()
    graph.TOP_K = args.top_k  # retrieve() reads this module-level value at call time

    questions = json.loads(GOLDEN.read_text(encoding="utf-8"))
    records = []
    print(f"Run: {args.label}   answer model: {ANSWER_MODEL}   top_k: {graph.TOP_K}   questions: {len(questions)}\n")
    for q in questions:
        start = time.perf_counter()
        s = graph.ask(q["question"])
        seconds = time.perf_counter() - start
        rec = {
            "id": q["id"], "question": q["question"], "search_query": s["search_query"],
            "expected": q["expected"], "reference": q["reference"],
            "retrieved_ids": [c["id"] for c in s["chunks"]],
            "contexts": [context_text(c) for c in s["chunks"]],
            "response": response_text(s),
            "citations": (s["answer"] or {}).get("citations", []),
            "needs_pharmacist": (s["answer"] or {}).get("needs_pharmacist"),
            "status": s["status"], "path": s["path"], "reply": s["reply"],
            "tokens": s["tokens"], "attempts": s["attempts"], "seconds": round(seconds, 2),
            "error": s["error"] or "",
            "trace_id": s["trace_id"],
        }
        records.append(rec)
        print(f"{q['id']:<4} {rec['status']:<17} {rec['seconds']:>5.2f}s  tokens {rec['tokens']:>5}  "
              f"cited: {', '.join(rec['citations']) or '-'}")
        time.sleep(PAUSE_SECONDS)

    langfuse.flush()
    out = EVALS / "results" / f"answers_{date.today().isoformat()}_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"label": args.label, "date": date.today().isoformat(), "top_k": graph.TOP_K,
               "model": ANSWER_MODEL, "records": records}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    statuses = {}
    for r in records:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    judged = sum(1 for r in records if r["response"] is not None)
    print("\nStatus counts: " + ", ".join(f"{k} {v}" for k, v in sorted(statuses.items())))
    print(f"Answers available for judging: {judged}/{len(records)}")
    print(f"Median time per question: {sorted(r['seconds'] for r in records)[len(records) // 2]:.2f}s   "
          f"total tokens: {sum(r['tokens'] for r in records)}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()