"""Milestone 10b: with the new answer prompt, gpt-oss-20b (the answer fallback) still reverses q07:
"get approval, then accept" instead of "do not accept unless approved; return it". Does more reasoning
effort fix it without breaking the rest? Prints its answers at low / medium effort next to the reference,
with seconds and output tokens (hidden reasoning is billed as output). Same retrieval and messages as the app.
Run: uv run python -X utf8 scripts/diag_answer_effort.py | Out-File evals/results/answer_effort_diag.txt -Encoding utf8
"""
import json
import textwrap
import time

from groq import BadRequestError

from counterdesk.answer import ANSWER_FALLBACK, MAX_TOKENS, Answer, build_messages, get_client
from counterdesk.graph import TOP_K
from counterdesk.hybrid import hybrid_search
from counterdesk.knowledge import PROJECT_ROOT
from counterdesk.rewrite import rewrite_for_search

EFFORTS = ["low", "medium"]
IDS = ["q07", "q26", "q17", "q14", "q19", "q02", "q10", "q12"]  # same eight as diag_answer_prompt.py


def wrap(text: str) -> str:
    return textwrap.fill(text, width=100, initial_indent="      ", subsequent_indent="      ")


def answer(messages: list[dict], effort: str) -> tuple[str, float, int]:
    """Up to 2 tries (JSON can fail). Returns (text, seconds of the last try, output tokens)."""
    for temperature in (0.0, 0.3):
        started = time.perf_counter()
        try:
            r = get_client().chat.completions.create(
                model=ANSWER_FALLBACK, messages=messages, temperature=temperature, max_tokens=MAX_TOKENS,
                response_format={"type": "json_schema", "json_schema": {
                    "name": "answer", "strict": True, "schema": Answer.model_json_schema()}},
                reasoning_effort=effort, include_reasoning=False,
            )
        except BadRequestError as e:
            last = f"FAILED: {str(e)[:120]}"
            continue
        a = Answer.model_validate_json(r.choices[0].message.content)
        text = f"{a.answer}   [cites {', '.join(a.citations) or '-'}; pharmacist {a.needs_pharmacist}]"
        return text, time.perf_counter() - started, r.usage.completion_tokens
    return last, time.perf_counter() - started, 0


def main():
    golden = {q["id"]: q for q in json.loads((PROJECT_ROOT / "evals" / "answer_golden.json").read_text(encoding="utf-8"))}
    totals = {e: [0.0, 0] for e in EFFORTS}
    print(f"Model: {ANSWER_FALLBACK}   efforts: {', '.join(EFFORTS)}\n")
    for qid in IDS:
        q = golden[qid]
        query, _ = rewrite_for_search(q["question"])
        hits = hybrid_search(query, TOP_K)
        messages = build_messages(q["question"], hits, standalone=query)
        print("=" * 100)
        print(f"{qid}  {q['question']}\n  REFERENCE:\n{wrap(q['reference'])}")
        for effort in EFFORTS:
            text, seconds, out = answer(messages, effort)
            totals[effort][0] += seconds
            totals[effort][1] += out
            print(f"  {effort.upper()}  ({seconds:.2f}s, {out} output tokens):\n{wrap(text)}")
    print("=" * 100)
    for effort, (secs, out) in totals.items():
        print(f"{effort:7} average {secs / len(IDS):.2f}s, {out / len(IDS):.0f} output tokens per answer")


if __name__ == "__main__":
    main()