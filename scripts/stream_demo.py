"""Milestone 10b: progress streaming. Staff see the first step after ~0.3 s instead of a blank wait
until the checked answer arrives. Cache off, so every model call is real.
Run: uv run python -X utf8 scripts/stream_demo.py
"""
import time

from counterdesk import cache, graph

QUESTIONS = [
    "The distributor delivered tablets that expire in four months",
    "fridge e current nei, ki korbo?",
    "Do we have paracetamol in stock?",
]


def main():
    cache.ENABLED = False
    graph.ask("warm-up: where do expired strips go?")  # loads models and indexes; not measured
    firsts, totals = [], []
    for q in QUESTIONS:
        print("=" * 90 + f"\n{q}")
        started = time.perf_counter()
        first = None
        for event in graph.ask_stream(q):
            elapsed = time.perf_counter() - started
            if event["type"] == "step":
                first = first if first is not None else elapsed
                print(f"  {elapsed:5.2f}s  {event['label']}")
            else:
                state = event["state"]
                print(f"  {elapsed:5.2f}s  ANSWER ({state['status']}): {state['reply'].splitlines()[0][:70]}")
        firsts.append(first)
        totals.append(elapsed)
    print("=" * 90)
    print(f"First progress shown after: {', '.join(f'{s:.2f}s' for s in firsts)}")
    print(f"Checked answer shown after: {', '.join(f'{s:.2f}s' for s in totals)}")


if __name__ == "__main__":
    main()