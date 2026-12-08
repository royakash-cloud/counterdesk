"""Milestone 10: eval gate. Fails if a change makes retrieval worse than the stored baseline.

Runs the golden set through hybrid search WITHOUT the LLM rewrite, so it needs no API key and gives
the same numbers every time. The gate fails if hit@k or MRR@10 drops more than `max_drop` (5 points)
below evals/gate_baseline.json. k is the number of chunks the answer model sees (graph.TOP_K), so
hit@k answers "did the model get the right rule?". Update the baseline file only on purpose,
after a change that beats it.

Run:  uv run pytest tests\\test_eval_gate.py -v
      uv run pytest -m "not eval"     # skip the tests that need the local index and embedding model
"""
import json
import re

import pytest

from counterdesk.knowledge import PROJECT_ROOT

GOLDEN = PROJECT_ROOT / "evals" / "retrieval_golden.json"
BASELINE = PROJECT_ROOT / "evals" / "gate_baseline.json"
GRAPH_FILE = PROJECT_ROOT / "src" / "counterdesk" / "graph.py"
SEARCH_DEPTH = 10


def norm(chunk_id: str) -> str:
    return chunk_id.replace(" ", "").upper()


def retrieval_metrics(retrieve, golden: list[dict], k: int, depth: int = SEARCH_DEPTH) -> dict:
    """hit@k and MRR@depth over the answerable golden questions."""
    hits, reciprocal = 0, 0.0
    answerable = [q for q in golden if q["expected"]]
    for q in answerable:
        want = {norm(e) for e in q["expected"]}
        ids = [norm(r["id"]) for r in retrieve(q["question"], top_k=depth)]
        rank = next((i for i, cid in enumerate(ids, start=1) if cid in want), None)
        if rank:
            reciprocal += 1 / rank
            hits += rank <= k
    return {f"hit@{k}": round(hits / len(answerable), 3), "mrr@10": round(reciprocal / len(answerable), 3)}


def gate_failures(metrics: dict, baseline: dict) -> list[str]:
    """One message per metric that fell more than max_drop below the baseline."""
    names = (f"hit@{baseline['k']}", "mrr@10")
    return [
        f"{name} {metrics[name]:.3f} is more than {baseline['max_drop']:.2f} below the baseline {baseline[name]:.3f}"
        for name in names
        if metrics[name] < baseline[name] - baseline["max_drop"]
    ]


def graph_top_k() -> int:
    """Read TOP_K from graph.py as text: importing graph would start Langfuse and need API keys."""
    match = re.search(r"^TOP_K\s*=\s*(\d+)", GRAPH_FILE.read_text(encoding="utf-8"), re.MULTILINE)
    assert match, "TOP_K not found in graph.py"
    return int(match.group(1))


# ---------- gate logic (no index or model needed) ----------

def test_baseline_k_matches_graph():
    """If someone changes TOP_K, the gate must be re-baselined for the new k."""
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert baseline["k"] == graph_top_k(), (
        f"graph.TOP_K is {graph_top_k()} but gate_baseline.json is for k={baseline['k']}: re-run the "
        "no-rewrite hybrid eval and update the baseline")


def test_gate_passes_at_baseline():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    hit = f"hit@{baseline['k']}"
    assert gate_failures({hit: baseline[hit], "mrr@10": baseline["mrr@10"]}, baseline) == []


def test_gate_allows_small_drop():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    hit = f"hit@{baseline['k']}"
    small = {hit: baseline[hit] - 0.04, "mrr@10": baseline["mrr@10"] - 0.04}
    assert gate_failures(small, baseline) == []


def test_gate_catches_big_drop():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    hit = f"hit@{baseline['k']}"
    failures = gate_failures({hit: baseline[hit] - 0.10, "mrr@10": baseline["mrr@10"]}, baseline)
    assert len(failures) == 1 and failures[0].startswith(hit)


def test_metrics_math():
    golden = [{"question": "a", "expected": ["SOP-01 §1"]}, {"question": "b", "expected": ["SOP-02 §2"]},
              {"question": "off", "expected": []}]
    ranked = {"a": ["SOP-01 §1", "x", "y"], "b": ["x", "y", "z", "SOP-02 §2"]}
    fake = lambda q, top_k: [{"id": i} for i in ranked[q]]
    mrr = round((1 + 1 / 4) / 2, 3)
    assert retrieval_metrics(fake, golden, k=3) == {"hit@3": 0.5, "mrr@10": mrr}
    assert retrieval_metrics(fake, golden, k=5) == {"hit@5": 1.0, "mrr@10": mrr}


# ---------- the real gate (needs data/chroma and the embedding model) ----------

@pytest.mark.eval
def test_retrieval_does_not_regress():
    from counterdesk.hybrid import hybrid_search

    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    metrics = retrieval_metrics(hybrid_search, golden, k=baseline["k"])
    hit = f"hit@{baseline['k']}"
    print(f"\nhybrid (no rewrite): {metrics}   baseline: {hit} {baseline[hit]}, mrr@10 {baseline['mrr@10']}")
    failures = gate_failures(metrics, baseline)
    assert not failures, "Retrieval got worse: " + "; ".join(failures)