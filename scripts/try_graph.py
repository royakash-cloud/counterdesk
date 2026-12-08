"""Milestone 4: run test questions through the graph, show each one's path, save the Mermaid diagram."""
from counterdesk.graph import RELEVANCE_THRESHOLD, ask, get_graph
from counterdesk.knowledge import PROJECT_ROOT

QUESTIONS = [
    "Senior pharmacist is out and a customer is asking for alprazolam. Can I give it?",
    "What details go in the H1 register?",
    "shelf e expired strip pelam, kothay rakhbo?",
    "The fridge stopped working because of a power cut",
    "customer extra discount chaiche, debo?",
    "We gave the wrong strength and the customer has already left",
    "What are the shop's opening hours on Sunday?",
    "What is the petrol price today?",
]


def main():
    print(f"Relevance threshold: {RELEVANCE_THRESHOLD}\n")
    for q in QUESTIONS:
        s = ask(q)
        top = ", ".join(f"{c['id']} {c.get('dense_score', c['score']):.3f}" for c in s["chunks"])
        print("=" * 90)
        print(f"Q: {q}")
        print(f"path:   {' -> '.join(s['path'])}")
        print(f"status: {s.get('status', '-')}   best: {s['best_score']:.3f}   tokens: {s.get('tokens', 0)}")
        print(f"top-3:  {top}")
        if s.get("bad_citations"):
            print(f"bad citations: {s['bad_citations']}")
        print("-" * 90)
        print(s["reply"])
        print()

    mermaid = get_graph().get_graph().draw_mermaid()
    out = PROJECT_ROOT / "docs" / "graph.mmd"
    out.write_text(mermaid, encoding="utf-8")
    print("=" * 90)
    print(mermaid)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()