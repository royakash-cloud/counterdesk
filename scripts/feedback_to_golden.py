"""Milestone 10: turn thumbs-down questions into golden-set candidates (run weekly).

Reads data/feedback.jsonl and writes evals/golden_candidates.json with every not-helpful question
from the last N days (default 7) that is not already in the golden set. Each candidate has an empty
"expected" list: a person labels the right SOP section(s), then moves it into
evals/retrieval_golden.json (and evals/answer_golden.json with a reference answer).
Never auto-label: labels made by the model would test the model against itself.

Run:  uv run python scripts\\feedback_to_golden.py [--days 7]
"""
import argparse
import json
from datetime import datetime, timedelta, timezone

from counterdesk.feedback import FEEDBACK_LOG
from counterdesk.knowledge import PROJECT_ROOT

GOLDEN = PROJECT_ROOT / "evals" / "retrieval_golden.json"
CANDIDATES = PROJECT_ROOT / "evals" / "golden_candidates.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()

    if not FEEDBACK_LOG.exists():
        print("No feedback yet (data/feedback.jsonl not found).")
        return
    since = datetime.now(timezone.utc) - timedelta(days=args.days)
    golden_questions = {q["question"].strip().lower() for q in json.loads(GOLDEN.read_text(encoding="utf-8"))}
    existing = json.loads(CANDIDATES.read_text(encoding="utf-8")) if CANDIDATES.exists() else []
    seen = {c["question"].strip().lower() for c in existing} | golden_questions

    new = []
    for line in FEEDBACK_LOG.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["helpful"] or datetime.fromisoformat(e["time"]) < since:
            continue
        key = e["question"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        new.append({
            "question": e["question"], "category": "", "expected": [],
            "from_feedback": {"time": e["time"], "comment": e["comment"], "status": e["status"],
                              "retrieved": e["retrieved"], "citations": e["citations"], "trace_id": e["trace_id"]},
        })

    CANDIDATES.write_text(json.dumps(existing + new, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Thumbs-down questions in the last {args.days} days: {len(new)} new candidate(s).")
    for c in new:
        print(f"  - {c['question']}   (comment: {c['from_feedback']['comment'] or '-'})")
    print(f"Saved: {CANDIDATES}  ({len(existing) + len(new)} total). Label 'expected' by hand before using them.")


if __name__ == "__main__":
    main()