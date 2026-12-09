# Retrieval comparison

Golden set: `evals/retrieval_golden.json`, 25 questions (22 answerable, 3 off-topic).
Run: `uv run python evals\eval_retrieval.py --label <label> [--retriever dense|bm25|hybrid|rerank|mmr] [--rewrite] [--oracle-filter]`
(search depth 10). Every retrieval change is compared with the baseline row. Keep only what beats it.
Time = median retrieval time per query with models loaded (rewrite call not included).

| Date | Label | Setup | hit@1 | hit@3 | MRR@10 | Time | Decision |
|---|---|---|---|---|---|---|---|
| 2026-12-07 | baseline | Dense only: all-MiniLM-L6-v2, Chroma cosine, 55 § chunks | 0.682 | 0.818 | 0.769 | 29 ms | Baseline |
| 2026-12-07 | rewrite | Dense + LLM rewrite of every question | 0.727 | 0.864 | 0.811 | 29 ms | Kept (Milestone 7) |
| 2026-12-08 | bm25 | BM25 only (rank-bm25, stopwords, "§3" -> "sec3") | 0.500 | 0.773 | 0.644 | - | Not alone: fails typos |
| 2026-12-08 | hybrid | Dense top-10 + BM25 top-10, Reciprocal Rank Fusion (k=60) | 0.773 | 0.955 | 0.864 | 28 ms | Beats baseline |
| 2026-12-08 | hybrid-rewrite | Hybrid + rewrite | **0.909** | **1.000** | **0.947** | 28 ms | **Kept: in the graph (Milestone 7b)** |
| 2026-12-08 | rerank | Hybrid top-20 -> cross-encoder/ms-marco-MiniLM-L-6-v2 -> top 3 | 0.636 | 0.909 | 0.782 | 524 ms | Worse without rewrite (typos, section numbers) |
| 2026-12-08 | rerank-rewrite | Rerank + rewrite | 0.955 | 1.000 | 0.977 | 660 ms | Not kept: +1 question at rank 1 for +630 ms and a 90 MB model |
| 2026-12-08 | mmr | MMR (lambda 0.7) over hybrid top-10 | 0.773 | 0.955 | 0.848 | 33 ms | No gain |
| 2026-12-08 | mmr-rewrite | MMR + rewrite | 0.909 | 1.000 | 0.947 | 48 ms | Not kept: identical to hybrid-rewrite |
| 2026-12-08 | oracle-filter | Hybrid + PERFECT category filter (best case) | 0.864 | 0.955 | 0.909 | 42 ms | Upper bound only |
| 2026-12-08 | oracle-filter-rewrite | Perfect category filter + rewrite | 0.955 | 1.000 | 0.970 | 55 ms | Not built: +1 question at rank 1 even when perfect |

## Baseline misses (not in top 3) and what fixed them

| Q | Question | Expected | Baseline rank | Fixed by |
|---|---|---|---|---|
| q02 | We gave the wrong strength and the customer has already left | SOP-07 §3 | 5 | Rewrite (rank 1) |
| q13 | bhul strip tule felechilam kintu dewar age dhorechi, kothay likhte hobe? | SOP-07 §4 | >10 | Rewrite (rank 2) |
| q18 | What does SOP-05 §3 say? | SOP-05 §3 | 4 | BM25 / hybrid (rank 1) |
| q19 | When do we use the DO NOT SELL awaiting review label? | SOP-04 §4 | 7 | BM25 / hybrid (rank 1) |

## Notes

- **Rewrite (Milestone 7):** fixed q02, q13, q14; Bengali-English hit@3 0.800 -> 1.000. Regressed q07 (rank 2 -> 8), which
  hybrid + rewrite brings back to rank 3. Cost: one extra LLM call and about 148 tokens per question.
- **Hybrid:** BM25 and dense fail on different questions (BM25 wins exact terms, loses typos; dense the opposite); rank fusion
  keeps both. Only chunks with a BM25 score above 0 take part in fusion. Also fixed failure-lab f06 (alprazolam + discount).
- **Reranker:** trained on English web search, so it hurts typos and section-number questions without the rewrite. With the
  rewrite it only reorders inside the top 3, which the answer model receives anyway. Revisit if 10b cuts top_k to 1-2.
- **MMR:** 55 short, mostly distinct sections leave little near-duplicate content; failure-lab topic coverage 11/11 for both.
- **Metadata filter:** categories in `hybrid.SOP_CATEGORY` (SOP-08 always included). A real filter needs a predicted category,
  which can be wrong and splits two-topic questions across categories; even a perfect one adds 1 question at rank 1.
- **hit@3 is at its ceiling (1.000)** on this golden set, so later changes are judged on hit@1 and MRR, and the golden set
  should grow (Milestone 10 feeds it).

## Relevance threshold

**0.25** on the best cosine score over all chunks (`dense_top1`). Below it, the question is treated as not covered.
With hybrid search (and any filter) the gate still uses this cosine score over all chunks, so the threshold keeps its meaning.

- Highest off-topic best-cosine score: 0.248 (q25, opening hours)
- Lowest correct top-1 score: 0.298 at baseline; 0.338 with hybrid + rewrite
- Margin is small and based on 3 off-topic questions: provisional. Re-check after every retrieval change.
  A reranker uses a different score scale, so pick a new threshold if the gate ever moves to reranker scores.
- Failure lab: f10 (GST portal, off-topic) scored 0.324, above the threshold; the answer model refused it.
## Milestone 10: golden set grows, top_k 3 → 5 (2026-12-08)

- New question **q26** "Can I sell a strip that expires in two months?" → SOP-05 §3, from a thumbs-down in chat_cli
  (CounterDesk answered "Yes"; the rule is "remove from sale three months before expiry").
- Why it was missed: vocabulary mismatch. Question: sell / expires / two months. SOP-05 §3: sale / expiry / three months.
  Only "months" is shared. Porter and Snowball stemmers do not merge expires/expiry or sell/sale, so stemming would not fix it.
- Golden set now 23 answerable + 3 off-topic.

| Run | hit@1 | hit@3 | hit@5 | MRR@10 | Note |
|---|---|---|---|---|---|
| hybrid + rewrite (q26 added) | 0.870 | 0.957 | 1.000 | 0.917 | q26 at rank 4 - only miss at 3 |
| hybrid, no rewrite (gate) | 0.739 | 0.913 | 0.957 | 0.837 | q13 not in top 10, q26 rank 4 |

**Answer-level test, 21 answer-golden questions:**

| top_k | Status | Total tokens | Median time | q26 |
|---|---|---|---|---|
| 3 | ok 21 | 17,397 | 1.43 s | cites SOP-05 §2, §4 - wrong "Yes" |
| 5 | ok 20, model_error 1 (q19) | 20,045 (+15%) | 1.75 s | cites SOP-05 §3 - correct "No" |

- q19 model_error at top_k 5 did not repeat (3/3 ok on re-run): one-off, not caused by the extra chunks.
- RAGAS (gpt-oss-120b) on the 5 questions whose citations changed: faithfulness 0.80 → 0.79, precision 0.833 → 0.781,
  recall 1.0 → 1.0. Means could not separate the two: verdicts read by hand showed ~7 of 11 "unsupported" claims were
  judge errors, and the wrong 3-chunk q26 answer still got recall 1.0.
- **Decision: TOP_K = 5.** Fixes a wrong answer on an expiry rule for +15% tokens and +0.3 s. Decided by reading
  answers and verdicts, not by the judge's means (only 5 questions judged).
- Gate (tests/test_eval_gate.py) now checks hit@5 (= TOP_K) and fails if TOP_K and the baseline's k differ.
  New baseline: hit@5 0.957, MRR@10 0.837.

**Threshold re-check (eval bug fixed):** the `top1` column used to show the cosine of the hybrid rank-1 chunk, not
the best cosine over all chunks (`dense_top1`, what the gate uses). Corrected numbers, hybrid no rewrite:
off-topic q23 0.213, q24 0.177, **q25 0.248**; lowest correct rank-1 0.298; lowest answerable in top 5 q14 0.261.
Threshold stays 0.25. **Known risk:** q25 is 0.002 below it; more off-topic questions are needed to set it properly.
## Milestone 10: RAGAS synthetic test set (2026-12-09)

- Generator: gpt-oss-120b (not the answering model), SOP-05 + SOP-06 (11 chunks), RAGAS 0.4.4
  `generate_with_chunks`. 12 questions in 4.3 min (asked for 10; RAGAS rounds up per question type).
- Read by hand: **kept 4 of 12** (s01, s05, s07, s12). Dropped 8: SOP wording or "According to SOP-05" (staff
  never say that), formal "pharmacy clerk" tone, near-duplicates, and one question that merged two different processes.
- **4 of 12 reference answers were wrong:** circular (s02), an invented step (s07), two processes blended into one (s09),
  self-contradiction "enter against the original bill" when there is no bill (s12). s07 and s12 kept with fixed references.
- Poor coverage: 4 of 12 came from the same SOP-05 §2+§3 pair; SOP-06 §2 and §5 got no questions.
- The 4 kept questions are labelled in `golden_candidates.json` (not yet in the golden sets, so the gate baseline
  stays as it is). Lesson: synthetic questions are a draft to edit, never a test set to use unread. Unread, they would
  inflate retrieval scores (SOP wording) and mislead the judge (wrong references).
- Gotchas: needs `rapidfuzz`; an async client crashed with "Event loop is closed" because RAGAS runs each stage in
  its own `asyncio.run()`. A sync OpenAI client fixed it.