"""Run every answerable golden question through answer_question and count statuses and retries.

Measures how often the answer step fails (model_error) and how often it needs a retry.
"""
import json
import time
from collections import Counter

from counterdesk.answer import MODEL, RETRY_TEMPERATURES, answer_question
from counterdesk.knowledge import PROJECT_ROOT

GOLDEN = PROJECT_ROOT / "evals" / "retrieval_golden.json"
PAUSE_SECONDS = 2  # stay under the free-tier tokens-per-minute limit


def main():
    golden = [q for q in json.loads(GOLDEN.read_text(encoding="utf-8")) if q["expected"]]
    statuses, attempts = Counter(), Counter()
    print(f"Model: {MODEL}   max attempts: {len(RETRY_TEMPERATURES)}   questions: {len(golden)}\n")
    for q in golden:
        r = answer_question(q["question"])
        statuses[r["status"]] += 1
        attempts[r["attempts"]] += 1
        cites = ", ".join(r["answer"].citations) if r["answer"] else "-"
        print(f"{q['id']:<4} {r['status']:<17} attempts {r['attempts']}  cites: {cites}")
        if r["error"]:
            print(f"     error: {r['error'][:200]}")
        time.sleep(PAUSE_SECONDS)

    print("\nStatus counts:  " + ", ".join(f"{k} {v}" for k, v in statuses.most_common()))
    print("Attempts used:  " + ", ".join(f"{k} try: {v}" for k, v in sorted(attempts.items())))
    print(f"model_error rate: {statuses['model_error']}/{len(golden)}")


if __name__ == "__main__":
    main()