"""Milestone 10b: gpt-oss-20b routes "Do we stock aspirin?" to stock but returns medicine "" (then the graph
falls back to SOP). Compares the current router with two fixes for the medicine field:
  clearer   = a clearer medicine rule ("" only if no medicine is named)
  med-first = the same rule, with medicine before route in the prompt and the schema, so the model
              writes the name before it decides the route
Questions are rewritten first and routed with call_structured, exactly as in the app.
Run: uv run python scripts/diag_router_medicine.py
"""
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict

from counterdesk.answer import ROUTER_MODEL, call_structured
from counterdesk.graph import ROUTER_PROMPT, Route
from counterdesk.rewrite import rewrite_for_search

ROUTE_RULES = """route = "stock" only if it asks whether a specific medicine is in our stock, how many we have,
or which batches or expiry dates we hold for it.
route = "sop" for everything else: procedures, rules, what to do, who to ask."""
MEDICINE_RULE = """medicine = the medicine named in the question, copied as written, with its strength if one is given
(e.g. "metformin", "amlodipine 5 mg"). Use "" only if no medicine is named."""

CLEARER_PROMPT = f"Classify a pharmacy staff question.\n{ROUTE_RULES}\n{MEDICINE_RULE}"
MEDICINE_FIRST_PROMPT = f"Classify a pharmacy staff question.\n{MEDICINE_RULE}\n{ROUTE_RULES}"


class RouteMedicineFirst(BaseModel):
    model_config = ConfigDict(extra="forbid")
    medicine: str
    route: Literal["stock", "sop"]


VARIANTS = {
    "current": (ROUTER_PROMPT, Route),
    "clearer": (CLEARER_PROMPT, Route),
    "med-first": (MEDICINE_FIRST_PROMPT, RouteMedicineFirst),
}
QUESTIONS = [  # (expected route, word the medicine must contain, question as typed)
    ("stock", "paracetamol", "Do we have paracetamol in stock?"),
    ("stock", "alprazolam", "alprazolam 0.25 koto gulo ache?"),
    ("stock", "insulin", "Is the insulin pen available?"),
    ("stock", "aspirin", "Do we stock aspirin?"),
    ("stock", "cetirizine", "Do we keep cetirizine?"),
    ("stock", "ibuprofen", "Do we stock ibuprofen?"),
    ("stock", "azithromycin", "Is there any azithromycin 500 left?"),
    ("stock", "ors", "ORS packet ache?"),
    ("sop", "", "Customer wants alprazolam but the senior pharmacist is out. Can I give it?"),
    ("sop", "", "The fridge stopped working because of a power cut"),
    ("sop", "", "Where should I place the expired strips I found on the shelf?"),
    ("sop", "", "Can I sell ibuprofen without a prescription?"),
]
TRIES = 2  # temperature 0, so tries mostly agree
PAUSE_SECONDS = 1.0


def route(prompt: str, schema: type[BaseModel], text: str) -> tuple[str, str]:
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
    try:
        response, _ = call_structured(messages, schema, "route", model=ROUTER_MODEL)
    except Exception as e:  # all retries failed
        return "FAILED", str(e)[:60]
    r = schema.model_validate_json(response.choices[0].message.content)
    return r.route, r.medicine.strip()


def main():
    right = dict.fromkeys(VARIANTS, 0)
    print(f"Router model: {ROUTER_MODEL}   {TRIES} tries per question per variant\n")
    for expected, word, typed in QUESTIONS:
        rewritten, _ = rewrite_for_search(typed)
        print(f"{typed}   (expected {expected})\n  rewrite:   {rewritten}")
        for name, (prompt, schema) in VARIANTS.items():
            results = []
            for _ in range(TRIES):
                got, medicine = route(prompt, schema, rewritten)
                ok = got == expected and (got == "sop" or word in medicine.lower())
                right[name] += ok
                results.append(f"{got} {medicine!r}" + ("" if ok else " WRONG"))
                time.sleep(PAUSE_SECONDS)
            print(f"  {name:10} " + " | ".join(results))
    n = len(QUESTIONS) * TRIES
    print("\n" + "   ".join(f"{name}: {right[name]}/{n} right" for name in VARIANTS))


if __name__ == "__main__":
    main()