"""Diagnose model_error: call Groq directly (no retry) and print the exact error.

Runs the questions that failed in try_memory_graph.py, 3 times each, with two settings:
  A = current call_model settings
  B = same, plus reasoning_format="hidden" (Groq docs: must be parsed or hidden with JSON mode)
"""
import time

from groq import APIStatusError

from counterdesk.answer import MODEL, Answer, build_messages, get_client
from counterdesk.vectorstore import search

QUESTIONS = [
    "A customer wants a cheaper brand instead of the one on the prescription. Can I swap it?",
    "and if it's alprazolam?",
    "What is the procedure for handling a request to substitute a prescribed medicine, "
    "specifically alprazolam, if the senior pharmacist is unavailable?",
]
TRIES = 3
PAUSE_SECONDS = 2  # stay under the free-tier tokens-per-minute limit


def call(messages, extra: dict):
    return get_client().chat.completions.create(
        model=MODEL,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": Answer.model_json_schema()},
        },
        temperature=0.0,
        **extra,
    )


def main():
    settings = {"A current": {}, "B hidden": {"reasoning_format": "hidden"}}
    totals = {name: [0, 0] for name in settings}  # [ok, failed]
    print(f"Model: {MODEL}\n")
    for q in QUESTIONS:
        messages = build_messages(q, search(q, 3))
        print("=" * 90)
        print(f"Q: {q}")
        for name, extra in settings.items():
            for i in range(1, TRIES + 1):
                try:
                    r = call(messages, extra)
                    Answer.model_validate_json(r.choices[0].message.content)
                    totals[name][0] += 1
                    print(f"  {name} try {i}: ok   ({r.usage.completion_tokens} completion tokens)")
                except APIStatusError as e:
                    totals[name][1] += 1
                    print(f"  {name} try {i}: {type(e).__name__} {e.status_code}")
                    print(f"      {str(e)[:600]}")
                except Exception as e:  # e.g. pydantic ValidationError
                    totals[name][1] += 1
                    print(f"  {name} try {i}: {type(e).__name__}: {str(e)[:300]}")
                time.sleep(PAUSE_SECONDS)
    print("=" * 90)
    for name, (ok, failed) in totals.items():
        print(f"{name}: {ok} ok, {failed} failed")


if __name__ == "__main__":
    main()