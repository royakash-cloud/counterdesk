# Retrieval comparison

Golden set: `evals/retrieval_golden.json`, 25 questions (22 answerable, 3 off-topic).
Run: `uv run python evals\eval_retrieval.py --label <label>` (search depth 10).
Every retrieval change is compared with the baseline row. Keep only what beats it.

| Date | Label | Setup | hit@1 | hit@3 | MRR@10 | normal | bengali_english | exact_term | typo | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-07 | baseline | Dense only: all-MiniLM-L6-v2, Chroma cosine, 55 § chunks | 0.682 | 0.818 | 0.769 | 0.889 | 0.800 | 0.600 | 1.000 | Baseline |

## Baseline misses (not in top 3)

| Q | Question | Expected | Rank | Planned fix |
|---|---|---|---|---|
| q02 | We gave the wrong strength and the customer has already left | SOP-07 §3 | 5 | 7b hybrid / rerank |
| q13 | bhul strip tule felechilam kintu dewar age dhorechi, kothay likhte hobe? | SOP-07 §4 | >10 | 7c multilingual model, 7d query rewrite |
| q18 | What does SOP-05 §3 say? | SOP-05 §3 | 4 | 7b BM25, metadata filter |
| q19 | When do we use the DO NOT SELL awaiting review label? | SOP-04 §4 | 7 | 7b BM25 |

## Relevance threshold

**0.25** on the top-1 cosine score. Below it, the question is treated as not covered (used by `check_relevance` in Milestone 4).

- Highest off-topic top-1 score: 0.248 (q25, opening hours)
- Lowest top-1 score among answerable questions that hit@3: 0.261 (q14)
- Only q13 (0.194) falls below, and it is a miss anyway
- Margin is 0.013, from 3 off-topic questions: provisional. Re-check after every retrieval change. A reranker uses a different score scale, so pick a new threshold if one is added.