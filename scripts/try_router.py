"""Milestone 5: router test. Stock questions should go to the MCP check_stock tool, SOP questions to retrieval."""
from counterdesk.graph import ask, get_graph
from counterdesk.knowledge import PROJECT_ROOT

QUESTIONS = [
    ("stock", "Do we have paracetamol in stock?"),
    ("stock", "alprazolam 0.25 koto gulo ache?"),
    ("stock", "Is the insulin pen available?"),
    ("stock", "Do we stock aspirin?"),
    ("sop", "Customer wants alprazolam but the senior pharmacist is out. Can I give it?"),
    ("sop", "The fridge stopped working because of a power cut"),
]


def main():
    correct = 0
    for expected, q in QUESTIONS:
        s = ask(q)
        ok = s["route"] == expected
        correct += ok
        print("=" * 90)
        print(f"Q: {q}")
        print(f"route: {s['route']} (expected {expected}) {'OK' if ok else 'WRONG'}   medicine: {s['medicine']!r}")
        print(f"path:  {' -> '.join(s['path'])}   status: {s['status']}   tokens: {s['tokens']}")
        if s.get("error"):
            print(f"error: {s['error'][:200]}")
        print("-" * 90)
        print(s["reply"].split("\n\nHAND OVER")[0])
        if "HAND OVER" in s["reply"]:
            print("[+ hand-over to senior pharmacist]")
    print("=" * 90)
    print(f"Router: {correct}/{len(QUESTIONS)} correct")

    out = PROJECT_ROOT / "docs" / "graph.mmd"
    out.write_text(get_graph().get_graph().draw_mermaid(), encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()