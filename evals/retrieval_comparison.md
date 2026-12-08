# Retrieval comparison

Golden set: `evals/retrieval_golden.json`, 25 questions (22 answerable, 3 off-topic).
Run: `uv run python evals\eval_retrieval.py --label <label>` (search depth 10).
Every retrieval change is compared with the baseline row. Keep only what beats it.

| Date | Label | Setup | hit@1 | hit@3 | MRR@10 | normal | bengali_english | exact_term | typo | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-07 | baseline | Dense only: all-MiniLM-L6-v2, Chroma cosine, 55 § chunks | 0.682 | 0.818 | 0.769 | 0.889 | 0.800 | 0.600 | 1.000 | Baseline |
| 2026-12-07 | rewrite | Baseline + LLM rewrite of every question into clear English before search (`--rewrite`) | 0.727 | 0.864 | 0.811 | 0.889 | 1.000 | 0.600 | 1.000 | **Kept** (Milestone 7) |

## Baseline misses (not in top 3)

| Q | Question | Expected | Rank | Planned fix |
|---|---|---|---|---|
| q02 | We gave the wrong strength and the customer has already left | SOP-07 §3 | 5 | 7b hybrid / rerank |
| q13 | bhul strip tule felechilam kintu dewar age dhorechi, kothay likhte hobe? | SOP-07 §4 | >10 | 7c multilingual model, 7d query rewrite |
| q18 | What does SOP-05 §3 say? | SOP-05 §3 | 4 | 7b BM25, metadata filter |
| q19 | When do we use the DO NOT SELL awaiting review label? | SOP-04 §4 | 7 | 7b BM25 |

## Rewrite (Milestone 7)

- Fixed: q02 rank 5 -> 1, q13 >10 -> 2, q14 rank 3 -> 1. Bengali-English hit@3 0.800 -> 1.000.
- Regressed: q07 rank 2 -> 8. The rewrite ("...tablets delivered by the distributor that expire in four months")
  pulled the expiry SOP (SOP-05) above the receiving rule (SOP-09 §3). Re-check in 7b.
- Unchanged: q18, q19 (exact terms). Rewriting can't fix these; they are the BM25 case for 7b.
- Off-topic scores unchanged (rewriter left them as typed): highest 0.248.
- Lowest correct top-1 score 0.298 -> 0.415, so the gap above the threshold is wider.
- Cost: one extra LLM call and about 148 tokens per question (for 10b).

## Relevance threshold

**0.25** on the top-1 cosine score. Below it, the question is treated as not covered (used by `check_relevance` in Milestone 4).

- Highest off-topic top-1 score: 0.248 (q25, opening hours)
- Lowest top-1 score among answerable questions that hit@3: 0.261 (q14) at baseline; 0.415 with rewrite
- Only q13 (0.194) fell below at baseline, and it was a miss anyway
- Margin was 0.013 from 3 off-topic questions: provisional. Re-check after every retrieval change. A reranker uses a different score scale, so pick a new threshold if one is added.
- Failure lab note: f10 (GST portal, off-topic) scored 0.324, above the threshold; the answer model refused it. The threshold alone does not stop every off-topic question.