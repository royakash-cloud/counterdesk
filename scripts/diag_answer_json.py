"""Milestone 10b: the answer step (qwen3.8-27b, strict JSON) still fails JSON (perf_run router-gptoss:
9 failed calls, 1 model_error). Compares qwen with gpt-oss-20b on the same prompts: each answer-golden
question is rewritten and retrieved once, as in the app, then each model answers it TRIES times with
no retries. Only JSON reliability, speed and cheap code checks here; answer quality is judged after.
Run: uv run python -X utf8 scripts/diag_answer_json.py
"""
import json
import statistics
import time

from groq import BadRequestError
from pydantic import ValidationError

from counterdesk.answer import CJK, MAX_TOKENS, MODEL, Answer, build_messages, get_client, reasoning_settings
from counterdesk.graph import TOP_K
from counterdesk.hybrid import hybrid_search
from counterdesk.knowledge import PROJECT_ROOT
from counterdesk.rewrite import rewrite_for_search

MODELS = [MODEL, "openai/gpt-oss-20b"]
TRIES = 2
PAUSE_SECONDS = 5.0  # qwen free tier: ~700 tokens per answer call, 8K tokens per minute


def call_answer(model: str, messages: list[dict]) -> tuple[Answer | None, str, float, int]:
    """One answer call, no retry. Returns (Answer, or None if the JSON failed; detail; seconds; output tokens)."""
    started = time.perf_counter()
    try:
        response = get_client().chat.completions.create(
            model=model,
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": Answer.model_json_schema()},
            },
            temperature=0.0,
            max_tokens=MAX_TOKENS,
            **reasoning_settings(model),
        )
    except BadRequestError as e:
        err = e.body.get("error", e.body) if isinstance(e.body, dict) else {}
        detail = err.get("failed_generation") or err.get("message") or str(e)
        return None, repr(detail[:120]), time.perf_counter() - started, 0
    seconds = time.perf_counter() - started
    content = response.choices[0].message.content or ""
    out = response.usage.completion_tokens
    try:
        return Answer.model_validate_json(content), "", seconds, out
    except ValidationError:
        return None, repr(content[:120]), seconds, out


def main():
    golden = json.loads((PROJECT_ROOT / "evals" / "answer_golden.json").read_text(encoding="utf-8"))
    stats = {m: {"json": 0, "cjk": 0, "bad_cite": 0, "no_cite": 0, "secs": [], "out": []} for m in MODELS}
    problems = []
    print(f"{len(golden)} questions x {TRIES} tries.   o = ok   C = Chinese/Japanese/Korean text   "
          f"B = cites a section it was not given   X = JSON failed\n")
    for q in golden:
        query, _ = rewrite_for_search(q["question"])
        hits = hybrid_search(query, TOP_K)
        given = {h["id"] for h in hits}
        messages = build_messages(q["question"], hits, standalone=query)
        marks = dict.fromkeys(MODELS, "")
        for _ in range(TRIES):
            for model in MODELS:  # alternate models so both see the same conditions
                answer, detail, seconds, out = call_answer(model, messages)
                s = stats[model]
                s["secs"].append(seconds)
                s["out"].append(out)
                if answer is None:
                    mark = "X"
                    problems.append(f"{q['id']}  {model:20} X  {detail}")
                else:
                    s["json"] += 1
                    s["no_cite"] += not answer.citations
                    bad = [c for c in answer.citations if c not in given]
                    if CJK.search(answer.answer):
                        mark = "C"
                        s["cjk"] += 1
                    elif bad:
                        mark = "B"
                        s["bad_cite"] += 1
                        problems.append(f"{q['id']}  {model:20} B  {bad}")
                    else:
                        mark = "o"
                marks[model] += mark
            time.sleep(PAUSE_SECONDS)
        print(f"{q['id']:4}  " + "   ".join(f"{m.split('/')[-1]:15} {marks[m]}" for m in MODELS))

    print("\nProblems:" if problems else "\nProblems: none")
    for line in problems:
        print("  " + line)

    n = len(golden) * TRIES
    print(f"\n{'model':20} {'valid JSON':>11} {'CJK':>4} {'bad cite':>8} {'no cite':>7} "
          f"{'median s':>9} {'max s':>6} {'avg out':>8}")
    for model, s in stats.items():
        print(f"{model:20} {s['json']:>5}/{n:<5} {s['cjk']:>4} {s['bad_cite']:>8} {s['no_cite']:>7} "
              f"{statistics.median(s['secs']):>9.2f} {max(s['secs']):>6.2f} {statistics.mean(s['out']):>8.0f}")


if __name__ == "__main__":
    main()