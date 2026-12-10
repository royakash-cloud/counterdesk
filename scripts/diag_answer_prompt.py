"""Milestone 10b: gpt-oss-20b (the answer fallback, ~1 in 3 answers) drops SOP steps and once turned an
exception into the main instruction (q07). Prints its answers with the current answer prompt and a
candidate next to the reference, for reading by hand. Same retrieval and messages as the app.
Run: uv run python -X utf8 scripts/diag_answer_prompt.py | Out-File evals/results/answer_prompt_diag.txt -Encoding utf8
"""
import json
import textwrap

from counterdesk.answer import ANSWER_FALLBACK, SYSTEM_PROMPT, Answer, build_messages, call_structured, check_answer
from counterdesk.graph import TOP_K
from counterdesk.hybrid import hybrid_search
from counterdesk.knowledge import PROJECT_ROOT
from counterdesk.rewrite import rewrite_for_search

OLD_RULE = ("- Keep the answer short and practical for counter staff. "
            "Put section ids only in citations, not in the answer text.")
NEW_RULES = """- Start with what staff must do by default. Give exceptions (such as senior pharmacist approval) as
  exceptions, never as the main instruction.
- Include every action the sections require for this case: what to do with the item, where it goes,
  what to record, and who decides. Keep it short: no background or reasons.
- Put section ids only in citations, never in the answer text."""
assert SYSTEM_PROMPT.count(OLD_RULE) == 1, "SYSTEM_PROMPT changed: update OLD_RULE"
CANDIDATE_PROMPT = SYSTEM_PROMPT.replace(OLD_RULE, NEW_RULES)

IDS = ["q07", "q26", "q17", "q14", "q19", "q02", "q10", "q12"]  # the weak four, then four multi-step checks


def wrap(text: str) -> str:
    return textwrap.fill(text, width=100, initial_indent="      ", subsequent_indent="      ")


def answer(messages: list[dict], prompt: str) -> str:
    messages = [{"role": "system", "content": prompt}, *messages[1:]]
    try:
        response, attempts = call_structured(messages, Answer, "answer", check=check_answer, model=ANSWER_FALLBACK)
    except Exception as e:  # all retries failed
        return f"FAILED: {str(e)[:150]}"
    a = Answer.model_validate_json(response.choices[0].message.content)
    return f"{a.answer}   [cites {', '.join(a.citations) or '-'}; pharmacist {a.needs_pharmacist}; tries {attempts}]"


def main():
    golden = {q["id"]: q for q in json.loads((PROJECT_ROOT / "evals" / "answer_golden.json").read_text(encoding="utf-8"))}
    print(f"Model: {ANSWER_FALLBACK}\n\nCandidate rules (replacing the 'Keep the answer short' rule):\n{NEW_RULES}\n")
    for qid in IDS:
        q = golden[qid]
        query, _ = rewrite_for_search(q["question"])
        messages = build_messages(q["question"], hits := hybrid_search(query, TOP_K), standalone=query)
        print("=" * 100)
        print(f"{qid}  {q['question']}\n  chunks: {', '.join(h['id'] for h in hits)}")
        print(f"  REFERENCE:\n{wrap(q['reference'])}")
        print(f"  CURRENT:\n{wrap(answer(messages, SYSTEM_PROMPT))}")
        print(f"  CANDIDATE:\n{wrap(answer(messages, CANDIDATE_PROMPT))}")


if __name__ == "__main__":
    main()