"""Milestone 10: print the judge's verdicts for some answers, to check the judge by hand.

Shows the question, CounterDesk's answer, the chunks it was given, and for each metric what the
judge decided: claim by claim for faithfulness, generated questions for relevancy.
Run:  uv run python scripts\\show_verdicts.py q07 q01 q09 q19 q10 [--eval path\\to\\answer_eval_*.json]
"""
import argparse
import json
import textwrap

from counterdesk.knowledge import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "evals" / "results"


def wrap(text: str, indent: str = "      ") -> str:
    return textwrap.fill(str(text), width=100, initial_indent=indent, subsequent_indent=indent)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--eval", help="answer_eval_*.json (default: the latest)")
    args = parser.parse_args()

    eval_path = args.eval or sorted(RESULTS.glob("answer_eval_*.json"))[-1]
    ev = json.loads(open(eval_path, encoding="utf-8").read())
    answers = {r["id"]: r for r in json.loads(open(ev["answers_file"], encoding="utf-8").read())["records"]}
    results = {r["id"]: r for r in ev["results"]}
    print(f"Eval: {eval_path}\n")

    for qid in args.ids:
        a, r = answers.get(qid), results.get(qid)
        if not a or not r:
            print(f"{qid}: not found\n")
            continue
        print("=" * 100)
        print(f"{qid}  scores: {r['scores']}")
        print(f"  QUESTION: {a['question']}")
        print(f"  SEARCHED: {a['search_query']}")
        print(f"  ANSWER:\n{wrap(a['response'])}")
        print(f"  CHUNKS GIVEN: {', '.join(a['retrieved_ids'])}")
        print(f"  REFERENCE:\n{wrap(a['reference'])}")
        for metric, steps in r.get("judge", {}).items():
            print(f"  --- {metric} ---")
            if metric in r.get("errors", {}):
                print(wrap("ERROR: " + r["errors"][metric]))
            for step in steps:
                out = step["output"]
                if step["step"] == "StatementGeneratorOutput":
                    print("    claims found in the answer:")
                    for s in out.get("statements", []):
                        print(wrap(f"- {s}"))
                elif step["step"] == "NLIStatementOutput":
                    print("    verdict per claim (1 = supported by the chunks):")
                    for s in out.get("statements", []):
                        print(wrap(f"[{s.get('verdict')}] {s.get('statement')}"))
                        print(wrap(f"reason: {s.get('reason')}", indent="          "))
                elif step["step"] == "AnswerRelevanceOutput":
                    print(wrap(f"generated question: {out.get('question')}   (noncommittal: {out.get('noncommittal')})"))
                else:
                    print(wrap(f"{step['step']}: {json.dumps(out, ensure_ascii=False)[:400]}"))
        print()


if __name__ == "__main__":
    main()