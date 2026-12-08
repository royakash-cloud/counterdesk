"""Milestone 7: failure-diagnosis lab.

Runs the hard questions in evals/failure_lab.json through the traced graph and gives each a first
verdict from what the trace records:
  retrieval failure   - a needed section is not in the top 3 (partial = some topics found, not all),
                        or it was there but the best score was below the relevance threshold
  generation failure  - the needed section WAS retrieved, but the answer said not covered,
                        cited a different section, or the model failed
  fine                - the answer cites a needed section (or an off-topic question was refused)
Read the replies too: "fine" here means "cited the right section", not "every word is right".

Run:  uv run python evals\\failure_lab.py --label before
Writes evals/results/failure_lab_<date>_<label>.json and .md (the per-run table).
evals/failures.md is the hand-written summary across runs, with notes.
"""
import argparse
import json
import time
from datetime import date

from counterdesk.graph import RELEVANCE_THRESHOLD, ask
from counterdesk.knowledge import PROJECT_ROOT
from counterdesk.tracing import langfuse

EVALS = PROJECT_ROOT / "evals"
QUESTIONS = EVALS / "failure_lab.json"
PAUSE_SECONDS = 2


def norm(cid: str) -> str:
    return cid.replace(" ", "").upper()


def verdict(q: dict, s: dict) -> tuple[str, str]:
    retrieved = {norm(c["id"]) for c in s["chunks"]}
    cited = {norm(c) for c in (s["answer"] or {}).get("citations", [])}
    status = s["status"]

    if not q["need"]:  # off-topic
        if status == "not_covered":
            return "fine", "refused"
        return "generation failure", f"answered an off-topic question ({status})"

    missing = [g for g in q["need"] if not any(norm(c) in retrieved for c in g)]
    if missing:
        found = len(q["need"]) - len(missing)
        label = "retrieval failure (partial)" if found else "retrieval failure"
        return label, "not in top 3: " + "; ".join(" or ".join(g) for g in missing)

    if s["route"] == "stock":
        return "routing failure", "sent to the stock tool instead of the SOPs"
    if "generate" not in s["path"]:
        return ("retrieval failure (below threshold)",
                f"best score {s['best_score']:.3f} < {RELEVANCE_THRESHOLD}; never reached the answer step")
    if status in ("model_error", "invalid_citation"):
        return "generation failure", status
    if status == "not_covered":
        return "generation failure", "right section retrieved, but answered not covered"
    uncited = [g for g in q["need"] if not any(norm(c) in cited for c in g)]
    if uncited:
        return "generation failure", "retrieved but not cited: " + "; ".join(" or ".join(g) for g in uncited)
    return "fine", "cites the needed section(s)"


def trace_url(trace_id) -> str:
    try:
        return langfuse.get_trace_url(trace_id=trace_id) or ""
    except Exception:
        return ""


def write_table(rows: list[dict], label: str, path):
    lines = [
        "# Failure lab",
        "",
        f"Run: `{label}`, {date.today().isoformat()}. Questions: `evals/failure_lab.json` (not in the golden set).",
        "Verdict is automatic from the trace data (retrieved ids, status, citations).",
        "",
        "| Id | Kind | Question | Searched with | Top 3 retrieved | Status | Cited | Verdict | Detail |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['kind']} | {r['question']} | {r['search_query']} | {', '.join(r['top3'])} | "
            f"{r['status']} | {', '.join(r['cited']) or '-'} | **{r['verdict']}** | {r['detail']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    args = parser.parse_args()

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    rows = []
    for q in questions:
        s = ask(q["question"])
        v, detail = verdict(q, s)
        row = {
            "id": q["id"], "kind": q["kind"], "question": q["question"], "need": q["need"],
            "search_query": s["search_query"], "route": s["route"], "path": s["path"],
            "top3": [c["id"] for c in s["chunks"]], "scores": [c.get("dense_score", c["score"]) for c in s["chunks"]],
            "status": s["status"], "cited": (s["answer"] or {}).get("citations", []),
            "reply": s["reply"], "verdict": v, "detail": detail,
            "tokens": s["tokens"], "attempts": s["attempts"], "trace_id": s["trace_id"],
        }
        rows.append(row)
        print("=" * 90)
        print(f"{q['id']} [{q['kind']}] {q['question']}")
        top = ", ".join(f"{i} {sc:.3f}" for i, sc in zip(row["top3"], row["scores"])) or "-"
        print(f"  top-3:   {top}")
        print(f"  status:  {row['status']}   cited: {', '.join(row['cited']) or '-'}   path: {' -> '.join(row['path'])}")
        print(f"  VERDICT: {v}  ({detail})")
        print("  reply:   " + row["reply"].split("\n\nHAND OVER")[0].replace("\n", "\n           "))
        time.sleep(PAUSE_SECONDS)

    langfuse.flush()
    for r in rows:
        r["trace_url"] = trace_url(r["trace_id"])

    out = EVALS / "results" / f"failure_lab_{date.today().isoformat()}_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    table = out.with_suffix(".md")
    write_table(rows, args.label, table)

    counts = {}
    for r in rows:
        key = r["verdict"].split(" (")[0]
        counts[key] = counts.get(key, 0) + 1
    print("=" * 90)
    print("Summary: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"Saved: {out}")
    print(f"Table: {table}")


if __name__ == "__main__":
    main()