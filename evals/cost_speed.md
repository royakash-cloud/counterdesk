# Milestone 10b: cost and speed

Measured with `evals/perf_run.py`: the 21 answer-golden questions through the full graph, one run each,
Groq free tier, 6 s pause between questions. List prices per 1M tokens (input/output):
qwen3.8-27b $0.80/$4.00, gpt-oss-20b $0.075/$0.30.

## Before and after

| Run (perf_run label) | Median | p90 | Max | model_error | Failed calls | Cost per 1,000 | Time outside model |
|---|---|---|---|---|---|---|---|
| baseline-v2: all qwen | 1.26 s | 9.89 s | 15.72 s | 1 | 18 | $1.11 | 90% |
| router-gptoss: router on gpt-oss-20b | 1.57 s | 2.90 s | 3.31 s | 1 | 9 | $0.98 | 69% |
| answer-cascade: qwen first, gpt-oss on failure | 1.50 s | 3.76 s | 4.79 s | 0 | 8 | $0.78 | 76% |
| **m10b-final**: + prompt rules + cut-off check | **1.68 s** | **2.30 s** | **3.56 s** | **0** | 10 | **$0.76** | 78% |

- p90 9.89 s -> 2.30 s, max 15.72 s -> 3.56 s, model errors 1 -> 0, cost down 32%.
- Median up 0.42 s: a gpt-oss route call takes ~0.45 s (qwen ~0.2 s when it works) and answers are a little longer.
- Repeated question (exact cache): 0.02-0.11 s instead of 1-2 s, no model calls (`scripts/cache_demo.py`).
- Streaming: first progress shown at 0.17-0.19 s, checked answer at ~1.2 s (`scripts/stream_demo.py`).
- All failed calls in m10b-final are qwen's first answer attempt (9 JSON failures, 1 cut-off); the fallback answered them.

## What changed, and the evidence

1. **Diagnosis.** qwen breaks down inside strict JSON (loops like `"stock":` repeated, `{"route"}`, garbage keys)
   even though Groq lists it for strict mode. Valid JSON: router 17/25, answers 29/42.
   gpt-oss-20b: 25/25 and 40/42 (`diag_router_json.py`, `diag_answer_json.py`).
2. **Router -> gpt-oss-20b.** Then a clearer medicine rule fixed "Do we stock aspirin?" returning an empty
   medicine: 22/24 -> 24/24 (`diag_router_medicine.py`); try_router 6/6.
3. **Answer cascade, not a switch.** Judge averages tied (faithfulness/relevancy 0.896/0.596 qwen vs
   0.887/0.632 gpt-oss), but reading the answers showed gpt-oss drops SOP steps and reversed q07.
   So qwen answers first; retries go to gpt-oss-20b.
4. **Answer prompt rules** (default action first, exceptions as exceptions; every required action; no SOP ids
   in the text). gpt-oss better on 4 of 8 checked answers, none worse (`diag_answer_prompt.py`); qwen better on
   q02, q12, q17, q19, q22, with one new small overreach (q26).
5. **Cut-off check.** qwen delivered two answers that stopped mid-sentence (q04 "...approved the.",
   q06 "...dosage form,"). A code check now retries them; it flagged exactly those 2 of 42 real answers,
   and caught q06 again live in m10b-final.
6. **Exact-match cache.** Key = model + every message + SOP file hash. Stock never cached; failed replies never
   stored. No semantic cache: pairs with different answers scored 0.995 (alprazolam 0.5 vs 0.25 mg) and
   0.970 (expires in 2 vs 4 months), above true paraphrases (0.936, 0.663, 0.594), so no threshold is safe.
7. **Streaming progress, not answer tokens.** The answer is shown only after the JSON, citation and text checks,
   so unchecked model text never reaches staff.
8. **Groq prompt caching** needs no code: automatic on gpt-oss (cached tokens seen); qwen reports none.

## Tried and rejected

| Change | Result | Why rejected |
|---|---|---|
| Rewrite on gpt-oss-20b | hit@5 1.000 -> 0.957, MRR 0.917 -> 0.808 | dropped key details (q06 brand out of stock, q01 senior out), mistranslated Banglish (q13) |
| Fallback at reasoning effort "medium" | fixed q07, broke q19 (no hand-over) and q14 | mixed result, 2.8x output tokens |
| gpt-oss-20b as the only answer model | 21/21 ok, but less complete answers | quality matters more than the error rate here |

## Caveats

- Single runs of 21 questions; Groq load varies by time of day. The fallback answered 7-10 of 21 per run.
- The judge (gpt-oss-120b) has a 200K tokens/day free limit (about 2-3 full judge runs), so only changed
  answers are re-judged. Decisions were made by reading answers; judge scores are a second signal.

## Next measured candidates

- A second qwen attempt before the fallback (would cut the fallback share; q07 is answered correctly by qwen).
- Tighten the "what to record" rule (q26 overreach).