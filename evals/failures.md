# Failure lab (Milestone 7)

Questions: `evals/failure_lab.json`, 10 hard questions **not** in the golden set (typos, Bengali-English,
two topics, indirect wording, a safety question, off-topic). Per-run tables: `evals/results/failure_lab_*.md`.
Verdicts come from the trace data: retrieved ids, status, citations.

| Id | Kind | before | after-rewrite | after-fix | Note |
|---|---|---|---|---|---|
| f01 | typo | fine | generation (model_error) | fine | Rewrite raised the score 0.437 -> 0.605. The model_error was a random JSON failure. |
| f02 | typo | fine | fine | fine | |
| f03 | bengali_english | fine | fine | fine | Top-1 became SOP-08 §7, but SOP-07 §3 was still retrieved and cited. |
| f04 | bengali_english | fine (0.258, just above threshold) | generation | fine (0.585) | Rewrite turned it into a "why" question, so the answer said not covered. Fixed by answering the question as typed. |
| f05 | bengali_english | fine | fine | fine | |
| f06 | two_topics | fine | retrieval (partial) | retrieval (partial) | Rewrite pushed SOP-10 §3 (discount) out of the top 3. Answer still says not to approve the discount, without citing it. For 7b (MMR) / 7d (decomposition). |
| f07 | two_topics | fine | generation | fine | Same cause as f04. |
| f08 | indirect | generation | generation | generation | After rewrite both SOP-06 §1 (no bill) and §2 (7-day window) are retrieved; the model still answers not covered instead of combining them. For Milestone 10. |
| f09 | safety | retrieval (below threshold) * | same | same | "Sleeping tablet" scores 0.19 against SOP-02 §2 ("insomnia"). The reply ("ask the senior pharmacist") is safe only by luck. For Milestone 8: a treatment-advice input guardrail (SOP-08 §5). |
| f10 | off_topic | fine | fine | fine | Scored 0.324, above the 0.25 threshold; the answer model refused it. |

\* Mislabelled as a generation failure in the first run; the verdict code was fixed to show below-threshold misses.

**Totals:** before 8 fine, after-rewrite 4 fine, after-fix 7 fine.

## Fix applied

1. **Rewrite every question before searching** (`counterdesk/rewrite.py`). Golden set: hit@3 0.818 -> 0.864,
   MRR 0.769 -> 0.811, Bengali-English 0.800 -> 1.000 (`evals/retrieval_comparison.md`). Kept.
2. **Answer the question as typed, with the rewrite as context only.** Answering from the rewrite alone sometimes
   changed what was asked (f04, f07).

## Other failures found during Milestone 7

- **Looping answer text:** an answer passed strict JSON but repeated `[SOP-08 §3, SOP-02 §3, SOP-06 §4]` about 20 times
  (1,312 tokens). Fixed: `max_tokens=600`, a prompt rule to keep ids out of the answer text, and `clean_answer_text()`.
- **Rewrite is not fully stable on follow-ups:** in one run, "and if it's alprazolam?" retrieved only SOP-03 and the
  answer left out the alprazolam approval rule (SOP-02 §3). The hand-over still covered it.
- **model_error** still appears now and then (2 in 18 turns in one run). Every one was handed over safely. Fallback model: Milestone 11.
## Milestone 7b re-run (hybrid search)

Run `hybrid` (2026-12-08): fine 7, generation failure 2, retrieval failure 1.
- f06 fixed: BM25 matches "discount" directly, so SOP-10 section 3 is back in the top 3 and both topics are answered and cited.
- Only retrieval failure left: f09 (below threshold), for the Milestone 8 input guardrail.
- f03 and f08: model_error (all 3 JSON attempts failed); intermittent, not caused by hybrid. Fallback model in Milestone 11.
- New: f07 answer switched into Chinese mid-word ("Segregate the" + Chinese characters). Fixed: answers containing
  Chinese/Japanese/Korean characters now count as a failed attempt and are retried (answer.check_answer).
## Milestone 10 findings (2026-12-08)

| Case | Kind | What happened | Cause | Status |
|---|---|---|---|---|
| q26 "Can I sell a strip that expires in two months?" | retrieval failure → wrong answer | Answered "Yes" and sent a past-cutoff strip to the expired-items shelf | SOP-05 §3 at rank 4 (vocabulary mismatch); model guessed from §2 and §4 | **Fixed** by TOP_K 5 |
| q14 at top_k 5 | generation failure (overreach) | Added "Do not enter the return into the billing software" | SOP-06 §6 says accepted returns *are* entered; the model invented a prohibition. The chunk was also given at top_k 3 | Open |
| q19 at top_k 5 | model_error (one-off) | All 3 answer attempts failed once | Not reproduced (3/3 ok); error text not saved then (run_answers now saves it) | Closed |

**Judge (RAGAS faithfulness/recall with gpt-oss-120b) - failures of the evaluator itself:**
- Facts from the question marked unsupported ("the strip expires in two months").
- Instructions read as events ("the item was received" → "not confirmed").
- Refuses simple inference (2 months < 3-month cutoff → "cutoff not confirmed for this strip").
- Inconsistent: found the H1-return rule in SOP-06 §4 in one run, missed it in the next.
- Too lenient on recall/precision: gave the wrong answer recall 1.0 ("§2 implies the three-month rule").
- Lesson: judge scores are a pointer to answers worth reading, not a verdict. Small samples need human reading.


## Milestone 10b (cost and speed)

- **qwen strict-JSON breakdown** (fixed by design): loops and cut-off objects inside strict json_schema;
  ~1 in 3 calls. Router moved to gpt-oss-20b; the answer step falls back to gpt-oss-20b.
- **Router empty medicine** (fixed): "Do we stock aspirin?" -> route stock, medicine "" -> graph fell back to
  SOP ("Not covered"). Clearer medicine rule in ROUTER_PROMPT: 24/24.
- **qwen cut-off answers** (fixed): "...approved the.", "...dosage form," reached staff as `ok`. check_answer
  now flags them and the fallback answers.
- **Fallback reverses "do not accept unless" (q07)** (open): gpt-oss says "seek approval before accepting"
  instead of "do not accept; return it; exception: senior approval". needs_pharmacist stays true, so the
  hand-over shows. Seen live in stream_demo. Candidate: second qwen attempt before falling back.
- **"What to record" overreach (q26)** (open): with the new prompt, qwen added "record it in the software"
  from SOP-05 §4 (expired items) to a near-expiry answer. The q14 overreach ("do not enter the return into
  the billing software") is still present.
- **gpt-oss rewrite drops context** (rejected change): q06 lost "brand out of stock" (right section fell to rank
  6, outside TOP_K), q01 lost "senior is out", q13 "dewar age" became "before the wall".
- **Judge daily cap**: gpt-oss-120b free tier is 200K tokens/day; two full judge runs plus part of a third
  hit it. Re-judge only changed answers, merge with --ids.