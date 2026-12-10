"""Milestone 12: before swapping sentence-transformers (torch) for fastembed (ONNX), check that the same
MiniLM model gives the same vectors both ways, and that no golden question's best-chunk score moves
across the 0.25 relevance threshold (the off-topic margin is only 0.002, q25 = 0.248).
Run: uv run python -X utf8 scripts/compare_embedders.py
"""
import json

import numpy as np
from fastembed import TextEmbedding
from sentence_transformers import SentenceTransformer

from counterdesk.knowledge import PROJECT_ROOT, load_sop, prepare_embedding_texts, split_sop

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
THRESHOLD = 0.25


def unit(vectors) -> np.ndarray:
    v = np.asarray(list(vectors), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main():
    golden = json.loads((PROJECT_ROOT / "evals" / "retrieval_golden.json").read_text(encoding="utf-8"))
    chunks = prepare_embedding_texts(split_sop(load_sop()))
    questions = [q["question"] for q in golden]
    torch_model, onnx_model = SentenceTransformer(MODEL), TextEmbedding(model_name=MODEL)

    vecs = {}
    for name, texts in (("chunks", chunks), ("questions", questions)):
        a, b = unit(torch_model.encode(texts)), unit(onnx_model.embed(texts))
        vecs[name] = (a, b)
        same = (a * b).sum(axis=1)  # cosine between the two versions of each text
        print(f"{name:9} n={len(texts):3}  torch vs onnx cosine: min {same.min():.5f}  mean {same.mean():.5f}")

    (ca, cb), (qa, qb) = vecs["chunks"], vecs["questions"]
    print(f"\nBest-chunk score per question (relevance threshold {THRESHOLD}):")
    crossed = 0
    for q, va, vb in zip(golden, qa, qb):
        ta, tb = float((ca @ va).max()), float((cb @ vb).max())
        flag = (ta < THRESHOLD) != (tb < THRESHOLD)
        crossed += flag
        print(f"  {q['id']}  {q.get('category', '')[:15]:15} torch {ta:.4f}  onnx {tb:.4f}  "
              f"diff {tb - ta:+.4f}" + ("  <-- CROSSES THE THRESHOLD" if flag else ""))
    print(f"\nQuestions crossing the threshold: {crossed}")


if __name__ == "__main__":
    main()