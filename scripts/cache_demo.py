"""Milestone 10b: what the exact-match cache saves, and why there is no semantic cache.

Part 1: asks four questions twice in one process (a fresh conversation each time). The second time,
rewrite, route and answer come from the cache; retrieval and the stock tool still run.
Part 2: cosine similarity between question pairs with the app's embedding model. Pairs with a
DIFFERENT correct answer score as high as true paraphrases, so no similarity threshold could make a
semantic cache safe.
Run: uv run python -X utf8 scripts/cache_demo.py
"""
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from counterdesk import cache, graph

QUESTIONS = [
    "Can I sell a strip that expires in two months?",
    "customer extra discount chaiche, debo?",
    "A customer says he has chest pain and wants something for gas",
    "Is there any alprazolam 0.5 mg in stock?",  # stock: route cached, stock tool runs live
]
PAIRS = [  # (label, a, b)
    ("DIFFERENT answer", "Can I give alprazolam without the senior pharmacist?",
     "Can I give clonazepam without the senior pharmacist?"),
    ("DIFFERENT answer", "Can I sell a strip that expires in two months?",
     "Can I sell a strip that expires in four months?"),
    ("DIFFERENT answer", "Is there any alprazolam 0.5 mg in stock?", "Is there any alprazolam 0.25 mg in stock?"),
    ("same answer", "Can I sell a strip that expires in two months?",
     "Is it okay to sell a strip with two months left before expiry?"),
    ("same answer", "The fridge stopped working because of a power cut",
     "What do I do when the medicine refrigerator loses power?"),
    ("same answer", "Should I give the customer an extra discount?", "customer extra discount chaiche, debo?"),
]


def main():
    print(f"Cache on: {cache.ENABLED}\n")
    graph.ask("warm-up: where do expired strips go?")  # loads models and indexes; not measured
    print(f"{'question':58} {'1st s':>6} {'2nd s':>6}  same reply")
    for q in QUESTIONS:
        times, replies = [], []
        for _ in range(2):
            started = time.perf_counter()
            state = graph.ask(q)  # no thread_id: a fresh conversation each time
            times.append(time.perf_counter() - started)
            replies.append(state["reply"])
        print(f"{q[:58]:58} {times[0]:>6.2f} {times[1]:>6.2f}  {replies[0] == replies[1]}")
    print(f"\nCache hits {cache.stats['hits']}, misses {cache.stats['misses']}")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print("\nWhy no semantic cache: cosine similarity of question pairs (same embedding model as search)")
    for label, a, b in PAIRS:
        va, vb = model.encode([a, b], normalize_embeddings=True)
        print(f"  {float(np.dot(va, vb)):.3f}  {label:16}  {a}  |  {b}")


if __name__ == "__main__":
    main()