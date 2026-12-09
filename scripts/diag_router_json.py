"""Milestone 10b: why router calls fail with Groq json_validate_failed, and whether another model fixes it.

Calls the router directly (no retries) TRIES times per question per model, on the same questions,
and prints what the model wrote when Groq rejected the JSON (failed_generation).
Run: uv run python scripts/diag_router_json.py
"""
import statistics
import time

from groq import BadRequestError
from pydantic import ValidationError

from counterdesk.answer import get_client
from counterdesk.graph import ROUTER_PROMPT, Route

# model -> extra request settings (reasoning settings differ per model family)
MODELS = {
    "qwen/qwen3.8-27b": {"reasoning_format": "hidden"},  # the current router settings
    "openai/gpt-oss-20b": {"reasoning_effort": "low", "include_reasoning": False},
}
QUESTIONS = [  # (expected route, router input: a rewritten standalone question)
    ("sop", "A customer has returned a medicine without a bill. What should I do?"),
    ("sop", "What should be recommended for a customer who has chest pain and wants something for gas?"),
    ("sop", "Where should I place the expired strips I found on the shelf?"),
    ("stock", "Is there any alprazolam 0.5 mg in stock?"),
    ("stock", "How many strips of paracetamol 650 mg do we have?"),
]
TRIES = 5
PAUSE_SECONDS = 1.5  # stay under the free-tier tokens-per-minute limits
MAX_TOKENS = 600     # same cap as call_structured


def call_router(model: str, extra: dict, question: str) -> tuple[str | None, str, float]:
    """One router call, no retry. Returns (route, or None if the JSON failed; detail; seconds)."""
    messages = [{"role": "system", "content": ROUTER_PROMPT}, {"role": "user", "content": question}]
    started = time.perf_counter()
    try:
        response = get_client().chat.completions.create(
            model=model,
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "route", "strict": True, "schema": Route.model_json_schema()},
            },
            temperature=0.0,
            max_tokens=MAX_TOKENS,
            **extra,
        )
    except BadRequestError as e:
        err = e.body.get("error", e.body) if isinstance(e.body, dict) else {}
        detail = err.get("failed_generation") or err.get("message") or str(e)
        return None, repr(detail[:150]), time.perf_counter() - started
    seconds = time.perf_counter() - started
    content = response.choices[0].message.content or ""
    try:
        r = Route.model_validate_json(content)
    except ValidationError:
        return None, repr(content[:150]), seconds
    return r.route, f"{content}  ({response.usage.completion_tokens} output tokens)", seconds


def main():
    print("Warm-up (not counted)...")
    for model, extra in MODELS.items():
        call_router(model, extra, QUESTIONS[0][1])

    calls = {m: [] for m in MODELS}  # model -> [(right route?, valid JSON?, seconds)]
    problems = []
    print(f"\n{TRIES} tries per question.  o = ok   W = wrong route   X = JSON failed\n")
    for expected, question in QUESTIONS:
        marks = {m: "" for m in MODELS}
        for _ in range(TRIES):
            for model, extra in MODELS.items():  # alternate models so both see the same conditions
                got, detail, seconds = call_router(model, extra, question)
                calls[model].append((got == expected, got is not None, seconds))
                mark = "o" if got == expected else ("X" if got is None else "W")
                marks[model] += mark
                if mark != "o":
                    problems.append(f"{model:20} {mark}  {question[:45]:45}  {detail}")
                time.sleep(PAUSE_SECONDS)
        for model in MODELS:
            print(f"{model:20} {marks[model]}  {question[:60]}")

    print("\nProblems:" if problems else "\nProblems: none")
    for line in problems:
        print("  " + line)

    print(f"\n{'model':20} {'valid JSON':>11} {'right route':>12} {'median s':>9} {'max s':>7}")
    for model, rows in calls.items():
        n = len(rows)
        secs = [s for _, _, s in rows]
        print(f"{model:20} {sum(v for _, v, _ in rows):>5}/{n:<5} {sum(r for r, _, _ in rows):>6}/{n:<5} "
              f"{statistics.median(secs):>9.2f} {max(secs):>7.2f}")


if __name__ == "__main__":
    main()