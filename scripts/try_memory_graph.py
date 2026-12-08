"""Milestone 4b, part 2: follow-up questions in the graph, without and with rewrite_question.

Thread staff-1 has a 3-turn conversation. Thread staff-2 asks the same follow-up with no history,
to check that threads don't share memory. Each turn is one Langfuse trace; each thread is one session.
"""
from counterdesk.graph import ask, get_graph
from counterdesk.tracing import langfuse

CONVERSATIONS = [
    ("staff-1", "A customer wants a cheaper brand instead of the one on the prescription. Can I swap it?"),
    ("staff-1", "and if it's alprazolam?"),
    ("staff-1", "what if the senior pharmacist is out today?"),
    ("staff-2", "and if it's alprazolam?"),
]


def run(rewrite: bool):
    graph = get_graph(rewrite)
    print("#" * 90)
    print(f"rewrite_question: {'ON' if rewrite else 'OFF'}")
    print("#" * 90)
    for thread, question in CONVERSATIONS:
        s = ask(question, thread_id=f"{thread}-rewrite-{'on' if rewrite else 'off'}", rewrite=rewrite)
        config = {"configurable": {"thread_id": f"{thread}-rewrite-{'on' if rewrite else 'off'}"}}
        n_msgs = len(graph.get_state(config).values["messages"])
        top = ", ".join(f"{c['id']} {c.get('dense_score', c['score']):.3f}" for c in s["chunks"])
        print(f"\n[{thread}] STAFF: {question}")
        print(f"  searched with: {s['search_query']}")
        print(f"  top-3:  {top}")
        print(f"  path:   {' -> '.join(s['path'])}")
        print(f"  status: {s['status']}   tokens: {s['tokens']}   messages in thread: {n_msgs}")
        print("  reply:  " + s["reply"].split("\n\nHAND OVER")[0].replace("\n", "\n          "))
        if "HAND OVER" in s["reply"]:
            print("          [+ hand-over to senior pharmacist]")
    print()


def main():
    run(rewrite=False)
    run(rewrite=True)
    langfuse.flush()


if __name__ == "__main__":
    main()