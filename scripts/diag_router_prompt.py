"""Milestone 10b: after the router moved to gpt-oss-20b, try_router.py sent "Do we stock aspirin?" to SOP.

Shows what the rewrite produced, then compares the current router prompt with a candidate on the
router test questions, rewritten first and routed with call_structured exactly as in the app.
Run: uv run python scripts/diag_router_prompt.py
"""
import time

from counterdesk.answer import ROUTER_MODEL, call_structured
from counterdesk.graph import ROUTER_PROMPT, Route
from counterdesk.rewrite import rewrite_for_search

CANDIDATE_PROMPT = """Classify a pharmacy staff question.
route = "stock" if it asks whether we have, stock, carry or keep a specific medicine, how many we have,
or which batches or expiry dates we hold for it.
route = "sop" for everything else: procedures, rules, what to do, who to ask, even if a medicine is named.
medicine = the medicine name and strength as written (e.g. "alprazolam 0.5 mg"), or "" if none."""

QUESTIONS = [  # (expected route, question as typed): the try_router.py set plus three more
    ("stock", "Do we have paracetamol in stock?"),
    ("stock", "alprazolam 0.25 koto gulo ache?"),
    ("stock", "Is the insulin pen available?"),
    ("stock", "Do we stock aspirin?"),
    ("stock", "Do we keep cetirizine?"),
    ("sop", "Customer wants alprazolam but the senior pharmacist is out. Can I give it?"),
    ("sop", "The fridge stopped working because of a power cut"),
    ("sop", "Where should I place the expired strips I found on the shelf?"),
]
TRIES = 3
PAUSE_SECONDS = 1.0


def route(prompt: str, text: str) -> tuple[str, str]:
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
    try:
        response, _ = call_structured(messages, Route, "route", model=ROUTER_MODEL)
    except Exception as e:  # all retries failed
        return "FAILED", str(e)[:60]
    r = Route.model_validate_json(response.choices[0].message.content)
    return r.route, r.medicine.strip()


def main():
    prompts = {"current": ROUTER_PROMPT, "candidate": CANDIDATE_PROMPT}
    right = dict.fromkeys(prompts, 0)
    print(f"Router model: {ROUTER_MODEL}   {TRIES} tries per question per prompt\n")
    for expected, typed in QUESTIONS:
        rewritten, _ = rewrite_for_search(typed)
        print(f"{typed}   (expected {expected})\n  rewrite:   {rewritten}")
        for name, prompt in prompts.items():
            results = []
            for _ in range(TRIES):
                got, medicine = route(prompt, rewritten)
                ok = got == expected and (got == "sop" or bool(medicine))  # stock needs a medicine to look up
                right[name] += ok
                results.append(f"{got} {medicine!r}" + ("" if ok else " WRONG"))
                time.sleep(PAUSE_SECONDS)
            print(f"  {name:10} " + " | ".join(results))
    n = len(QUESTIONS) * TRIES
    print("\n" + "   ".join(f"{name}: {right[name]}/{n} right" for name in prompts))


if __name__ == "__main__":
    main()