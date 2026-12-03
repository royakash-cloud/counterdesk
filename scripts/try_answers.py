from counterdesk.answer import answer_question

questions = [
    "Customer wants alprazolam but the senior pharmacist is not in the shop",
    "The fridge stopped working because of a power cut",
    "Customer wants to return insulin bought yesterday",
    "We gave the wrong strength and the customer has already left",
    "What time does the shop open on Sundays?",   # not in any SOP
]
for q in questions:
    r = answer_question(q)
    print(f"\nQ: {q}")
    print(f"  status: {r['status']}   tokens: {r['tokens']}   retrieved: {r['retrieved']}")
    a = r["answer"]
    if a is None:
        print("  (no answer: model failed twice)")
        continue
    print(f"  needs_pharmacist: {a.needs_pharmacist}   cited: {a.citations}")
    print(f"  answer: {a.answer}")
    if r["bad_citations"]:
        print(f"  BAD CITATIONS: {r['bad_citations']}")