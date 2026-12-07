"""Milestone 6: run five questions as traced turns, show how each one will look in Langfuse.

Question 1 contains a made-up name and phone number: check in Langfuse that they appear as
[NAME] and [PHONE] everywhere in that trace (root input, node outputs, LLM generations).
"""
import time

from counterdesk.graph import ask
from counterdesk.tracing import langfuse, mask_text

QUESTIONS = [
    "Customer Ramesh Sen (98300 12345) wants an extra discount. Can I give it?",
    "Do we have insulin in stock?",
    "The fridge stopped working because of a power cut",
    "What details go in the H1 register?",
    "What is the petrol price today?",
]


def trace_url(trace_id: str | None) -> str:
    try:  # needs a call to Langfuse; never let it break the run
        return langfuse.get_trace_url(trace_id=trace_id) or "(no url)"
    except Exception as e:
        return f"(unavailable: {type(e).__name__})"


def main():
    for q in QUESTIONS:
        start = time.perf_counter()
        s = ask(q)
        seconds = time.perf_counter() - start
        print("=" * 90)
        print(f"Q:          {q}")
        print(f"in Langfuse: {mask_text(q)}")
        print(f"path:       {' -> '.join(s['path'])}")
        print(f"status: {s['status']}   tokens: {s['tokens']}   time: {seconds:.2f}s")
        print(f"trace:      {trace_url(s['trace_id'])}")
    langfuse.flush()  # short script: send everything before exiting
    print("=" * 90)
    print("Flushed. Open the first trace and check the name and phone number are masked.")


if __name__ == "__main__":
    main()