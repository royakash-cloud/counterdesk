"""Milestone 10b: time, tokens and cost per question through the full graph. Run before and after
every cost/speed change, and compare the saved files.

For each answer-golden question: total time, time per step (rewrite, route, retrieve, answer),
input/output tokens per model call (incl. hidden reasoning and prompt-cache hits), and cost at the
provider's list price - even on the free tier, so the numbers mean something for a paid deployment.
There is no streaming yet, so the first thing staff see arrives at the total time.

Run:  uv run python -X utf8 evals\\perf_run.py --label baseline
      uv run python -X utf8 evals\\perf_run.py --label quick --limit 5
"""
import argparse
import json
import statistics
import time
from collections import defaultdict
from datetime import date

from counterdesk import graph, usage
from counterdesk.answer import MODEL, ROUTER_MODEL
from counterdesk.knowledge import PROJECT_ROOT

GOLDEN = PROJECT_ROOT / "evals" / "answer_golden.json"
RESULTS = PROJECT_ROOT / "evals" / "results"
STEPS = ("rewrite", "route", "retrieve", "answer")
# USD per 1M tokens (input, output), Groq list prices. Check console.groq.com/docs/models before
# quoting; preview-model prices change. Unknown models are shown without a cost.
PRICES = {"qwen/qwen3.8-27b": (0.80, 4.00), "openai/gpt-oss-20b": (0.075, 0.30)}


def call_cost(c: dict) -> float | None:
    if c["model"] is None:
        return 0.0
    price = PRICES.get(c["model"])
    if price is None:
        return None
    return (c["input"] * price[0] + c["output"] * price[1]) / 1_000_000


def summarise(qid: str, state: dict, seconds: float, calls: list[dict]) -> dict:
    step_seconds = defaultdict(float)
    for c in calls:
        step_seconds[c["step"]] += c["seconds"]
    model_calls = [c for c in calls if c["model"]]
    costs = [call_cost(c) for c in calls]
    return {
        "id": qid, "status": state["status"], "path": state["path"], "seconds": round(seconds, 3),
        "step_seconds": {k: round(v, 3) for k, v in step_seconds.items()},
        "model_calls": len(model_calls),
        "failed_calls": sum(1 for c in model_calls if not c["ok"]),
        "input": sum(c["input"] for c in calls), "output": sum(c["output"] for c in calls),
        "reasoning": sum(c["reasoning"] for c in calls), "cached": sum(c["cached"] for c in calls),
        "cost_usd": None if None in costs else round(sum(costs), 7),
        "calls": calls,
    }

def outside_model_share(rows: list[dict]) -> float:
    """Share of successful model-call time that Groq did not spend on the model (its usage.total_time)."""
    calls = [c for r in rows for c in r["calls"] if c["model"] and c["ok"] and c["server_seconds"] is not None]
    wall = sum(c["seconds"] for c in calls)
    return (wall - sum(c["server_seconds"] for c in calls)) / wall if wall else 0.0


def pct(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p * (len(values) - 1))))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--pause", type=float, default=6.0,
                        help="seconds between questions: ~900 tokens each must stay under 8K tokens/minute")
    args = parser.parse_args()

    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    if args.limit:
        golden = golden[: args.limit]
    print(f"Run: {args.label}   questions: {len(golden)}   TOP_K: {graph.TOP_K}   model: {MODEL}   router: {ROUTER_MODEL}\n")

    graph.ask("warm-up: where do expired strips go?")  # loads models and indexes; not measured

    rows = []
    print(f"{'id':5} {'status':13} {'total':>6} " + " ".join(f"{s:>8}" for s in STEPS)
          + f" {'in':>6} {'out':>5} {'reason':>6} {'cache':>5} {'USD':>9}")
    for q in golden:
        usage.start()
        started = time.perf_counter()
        state = graph.ask(q["question"])
        seconds = time.perf_counter() - started
        row = summarise(q["id"], state, seconds, usage.take())
        rows.append(row)
        steps = " ".join(f"{row['step_seconds'].get(s, 0):8.2f}" for s in STEPS)
        cost = "-" if row["cost_usd"] is None else f"{row['cost_usd']:.6f}"
        flag = f"  ({row['failed_calls']} failed call)" if row["failed_calls"] else ""
        print(f"{q['id']:5} {row['status']:13} {seconds:6.2f} {steps} {row['input']:6} {row['output']:5} "
              f"{row['reasoning']:6} {row['cached']:5} {cost:>9}{flag}")
        time.sleep(args.pause)

    totals = [r["seconds"] for r in rows]
    n = len(rows)
    step_share = {s: sum(r["step_seconds"].get(s, 0) for r in rows) / sum(totals) for s in STEPS}
    per_step_tokens = defaultdict(lambda: [0, 0])
    for r in rows:
        for c in r["calls"]:
            per_step_tokens[c["step"]][0] += c["input"]
            per_step_tokens[c["step"]][1] += c["output"]
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    summary = {
        "label": args.label, "date": date.today().isoformat(), "questions": n,
        "top_k": graph.TOP_K, "model": MODEL, "router_model": ROUTER_MODEL,
        "median_seconds": round(statistics.median(totals), 3), "p90_seconds": round(pct(totals, 0.9), 3),
        "max_seconds": round(max(totals), 3),
        "time_share": {s: round(v, 3) for s, v in step_share.items()},
        "avg_input": round(sum(r["input"] for r in rows) / n, 1),
        "avg_output": round(sum(r["output"] for r in rows) / n, 1),
        "avg_reasoning": round(sum(r["reasoning"] for r in rows) / n, 1),
        "avg_cached": round(sum(r["cached"] for r in rows) / n, 1),
        "avg_tokens_by_step": {s: [round(i / n, 1), round(o / n, 1)] for s, (i, o) in per_step_tokens.items()},
        "cost_per_question_usd": round(sum(costs) / len(costs), 7) if costs else None,
        "cost_per_1000_usd": round(1000 * sum(costs) / len(costs), 3) if costs else None,
        "failed_calls": sum(r["failed_calls"] for r in rows),
        "outside_model_share": round(outside_model_share(rows), 3),
        "statuses": dict(sorted({s: sum(1 for r in rows if r["status"] == s) for s in {r["status"] for r in rows}}.items())),
    }

    print(f"\nTotal time: median {summary['median_seconds']:.2f}s   p90 {summary['p90_seconds']:.2f}s   "
          f"max {summary['max_seconds']:.2f}s   (no streaming: staff see nothing until the end)")
    print("Share of time: " + "   ".join(f"{s} {v:.0%}" for s, v in summary["time_share"].items()))
    print(f"Tokens per question: input {summary['avg_input']}, output {summary['avg_output']} "
          f"(of which hidden reasoning {summary['avg_reasoning']}), cached {summary['avg_cached']}")
    print("  by step (input/output): " + "   ".join(
        f"{s} {v[0]:.0f}/{v[1]:.0f}" for s, v in summary["avg_tokens_by_step"].items() if s != "retrieve"))
    if summary["cost_per_question_usd"] is not None:
        print(f"Cost at list price: ${summary['cost_per_question_usd']:.6f} per question, "
              f"${summary['cost_per_1000_usd']:.2f} per 1,000 questions")
    print(f"Statuses: {summary['statuses']}   failed model calls: {summary['failed_calls']}")
    print(f"Time outside the model (network, queueing, rate-limit retries): {summary['outside_model_share']:.0%} "
          f"of model-call time")
    failed = [(r["id"], c) for r in rows for c in r["calls"] if c["model"] and not c["ok"]]
    if failed:
        print("\nFailed model calls:")
        for qid, c in failed:
            print(f"  {qid}  {c['step']:7} attempt {c['attempt']}  {c['seconds']:5.2f}s  {c['error'][:110]}")

    out = RESULTS / f"perf_{summary['date']}_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "questions": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()