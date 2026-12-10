# CounterDesk interview prep

Topics to revise once the build is done. Practice bank: the pink interview cards in the CounterDesk Build Tracker.
Extended at the end of each milestone.

## Milestone 1 - Fresh setup
- Why secrets live in .env and .gitignore; what to do if a key leaks (rotate it)
- uv, uv.lock and reproducible installs vs requirements.txt
- src layout and editable installs
- Model IDs change: check the provider's current list

## Milestone 2 - Knowledge base and retrieval
- Chunking by § section vs fixed-size chunks; every chunk carries its own citation
- Adding SOP and section titles before the text so short chunks keep their meaning
- Embeddings: all-MiniLM-L6-v2, 384 dimensions, normalised vectors
- Cosine similarity vs L2 distance; why they rank the same on normalised vectors
- Why off-topic questions still return results (nearest neighbour always answers)

## Milestone 3 - Vector store and structured answers
- What a vector database adds over a NumPy array (persistence, metadata, scale)
- Chroma distance vs similarity (score = 1 - distance); cosine space vs default L2
- HNSW: approximate search, speed vs recall
- Safe re-indexing: delete and rebuild the collection
- Structured output: Pydantic model, strict JSON schema, retry on validation failure
- Checking citations in code against retrieved ids; prompts are requests, not guarantees
- Stopping the model from answering from its own knowledge
- Finding: gpt-oss-20b answers from wrong chunks on a retrieval miss; Qwen says not covered

## Milestone 3b - Retrieval golden set
- Golden set: why hand-labelled ground truth, not model-made labels
- hit@1, hit@3, MRR: what each measures and why you need more than one
- Recall vs precision in retrieval; why recall comes first
- Relevance thresholds: picking one from score evidence (off-topic max vs answerable min) and re-checking it after changes
- Per-category results (Bengali-English, exact terms, typos) to find weak spots
- Baseline: hit@1 0.682, hit@3 0.818, MRR 0.769; threshold 0.25 (provisional)
## Milestone 4 - LangGraph workflow
- Why a graph instead of one long function: testable nodes, visible branches
- State design: TypedDict, what belongs in state (data) vs outside (clients, models)
- Reducers: Annotated[list, operator.add] to append (the path list) vs overwrite
- Conditional edges and routing functions; START and END
- Relevance gate before the LLM: off-topic questions cost 0 tokens
- Safe failure routes: invalid citation or model error goes to hand-over, never shown to staff
- Hand-over message built in code from SOP-08 section 7 (request, what was checked, reason)
- Faithfulness slip seen: alprazolam answer used SOP-03 wording but cited only SOP-02 (for Milestone 10)
- Printing the graph as Mermaid (docs/graph.mmd)

## Milestone 4b - Conversation memory
- Chat memory = resending history every call; prompt tokens grow each turn (829 -> 1372 over 6 turns)
- Trimming (system + last N messages): caps cost but forgets early turns (lost SOP-03 citations from turn 1)
- Trimming vs summarising: free but forgetful vs extra call but keeps the gist
- Why follow-ups break RAG: retrieval only sees "and if it's alprazolam?", so it found returns rules (SOP-06) instead of substitution (SOP-03)
- Query rewriting into a standalone question before retrieval; top score 0.573 -> 0.728 on the follow-up
- LangGraph memory: messages with add_messages reducer, MemorySaver checkpointer, thread_id per staff session
- Per-turn state reset: with a checkpointer, old fields (answer, tokens, path) leak into the next turn unless reset
- Strict JSON reliability: json_validate_failed even in strict mode; Groq requires reasoning_format parsed/hidden with JSON mode
- Measured fix: hidden reasoning + 3 attempts; model_error 1/22, but 7/22 needed a retry (cost and latency, for 10b)
- Record the exact error text and attempts so failures can be diagnosed (feeds tracing in Milestone 6)

## Milestone 5 - MCP stock tool
- MCP tool vs resource: action with arguments (check_stock) vs read-only content by URI (sop://SOP-05)
- Business rules inside the server (SOP-05 section 3 expiry cutoff) so no client can skip them
- Testing with FastMCP's in-memory client: list_tools, call_tool, read_resource, no network or subprocess
- Clean errors to the client (ResourceError for an unknown SOP id)
- Router node: strict-JSON classifier (route + medicine) after query rewrite; falls back to SOP retrieval on failure
- Tool answers formatted in code, not by the LLM, so stock numbers cannot be invented
- Matching details: whole-word plus plural, strength normalisation ("0.5mg" = "0.5 mg"), typo suggestions
- Cost seen: router adds about 135 tokens to every question (for small-model routing in 10b)
- Sync graph calling an async MCP client with asyncio.run (revisit when serving from async FastAPI)

## Milestone 6 - Tracing with Langfuse
- Trace vs span: one turn = one trace (counterdesk-turn); each node, LLM call and tool call = a span inside it
- Sessions: thread_id passed as Langfuse session_id, so a staff conversation groups together
- Generation spans record model, temperature, attempt and token usage; failed JSON attempts show as ERROR
- capture_input=False on nodes: the input is the whole state, so record each node's output instead
- Masking at the source (Langfuse mask hook, in-process before export): phones (10+ digits), emails, names after customer/patient/Mr/Mrs
- Found by testing: the model repeated a name without "customer" in front; fix = remember names once seen and mask them everywhere
- Limits: rule-based masking misses lowercase Banglish names; the LLM provider still sees the unmasked text
- Tracing must never break answers: wrong keys gave 401 export errors in the log, answer still returned, flush 0.21s
- Cold start seen in traces: first SOP question about 12-15s (embedding model load); warm answers about 1-2.5s
- Debugging order from a trace: right chunks retrieved? If not, retrieval failure; if yes, generation failure

## Milestone 7 - Failure-diagnosis lab
- Separate hard question set (not the golden set) so fixes are not tuned on the test itself
- Auto verdict from trace data: retrieval failure (needed section not in top 3, or below threshold) vs generation failure (retrieved but not covered, wrong citation, model error)
- Labels need checking by hand: f09 was first mislabelled; it was a below-threshold retrieval miss
- Fix: rewrite every question into clear English before search; golden hit@3 0.818 -> 0.864, MRR 0.769 -> 0.811, Banglish 0.800 -> 1.000
- Side effect caught: answering from the rewrite changed the question ("why is the price higher?"); fix = answer the question as typed, rewrite as context only
- Fixes can move failures around: rewrite helped retrieval but pushed a second topic out of the top 3 (f06); measure both sets after every change
- Looping output can pass strict JSON: cap max_tokens, keep ids out of answer text, clean the text in code
- Confident wrong citation seen (q13 cited SOP-05 section 4 for a near-miss question): for faithfulness checks in Milestone 10
- Threshold is not the only gate: an off-topic question scored 0.324 and was refused by the answer model

## Milestone 7b - Hybrid search and reranking
- BM25 vs embeddings: BM25 rewards rare exact words (section numbers, "DO NOT SELL"), embeddings handle typos and paraphrase
- Reciprocal Rank Fusion: fuse by rank (1 / (60 + rank)) because BM25 and cosine scores are on different scales
- Only fuse BM25 results that match at least one keyword (all-zero scores = noise)
- Results: hybrid + rewrite hit@1 0.909, hit@3 1.000, MRR 0.947, 28 ms per query (baseline 0.682 / 0.818 / 0.769)
- Cross-encoder reranker: reads question and chunk together; +1 question at rank 1 for +630 ms and a 90 MB model, hurt typos without rewrite; not kept
- Bi-encoder vs cross-encoder: why rerank only a small candidate pool
- MMR: relevance minus similarity to chunks already picked; no gain on 55 distinct sections
- Metadata filter measured with a perfect (oracle) category first: upper bound +1 question, so a predicted filter was not built
- Measure the best case before building a feature; keep the relevance gate on the same score the threshold was set with
- Golden set at its hit@3 ceiling: judge later changes on hit@1 and MRR, and grow the set
- Output check found live: Qwen switched into Chinese mid-answer; now a code check triggers a retry
## Milestone 10: Answer evaluation

- Retrieval eval vs answer eval: hit@k/MRR test the search; reference answers + a judge test the answer.
- RAGAS metrics and what each catches: faithfulness (claims not in the chunks), answer relevancy (doesn't address
  the question), context precision (useless chunks ranked high), context recall (retrieval missed facts the reference needs).
- LLM-as-judge: use a different, stronger model than the answering one. Biases seen here: claims taken out of context
  (facts from the question marked unsupported, instructions read as events), refusing simple inference (2 < 3 months),
  inconsistency between runs, too lenient on recall. Read the verdicts, don't trust the means; n=5 is noise.
- Judge reliability: max_tokens, reasoning effort, retries, re-scoring only the failed ids.
- Why answer relevancy was low: it compares embeddings of questions generated from the answer; MiniLM scores short
  paraphrases low.
- top_k trade-off: more chunks = better recall, more tokens, more distraction. 3 → 5 fixed a wrong "Yes" on an expiry
  rule for +15% tokens. hit@k must use the same k the model sees.
- Eval gate in pytest: deterministic (no LLM in it), tolerance of one question, baseline changed only on purpose, plus
  a test that fails if TOP_K and the baseline's k drift apart.
- Feedback loop: thumbs up/down → Langfuse score + masked log → weekly candidates → hand-labelled golden questions.
  The q26 failure was found exactly this way.
- Vocabulary mismatch (sell/sale, expires/expiry, two/three months): why stemming doesn't fix it; options are
  more chunks, synonyms, query expansion.
- Measure what the gate uses: the threshold display showed the wrong score and hid a 0.002 margin.
- Synthetic test sets: how RAGAS builds them (knowledge graph → personas → scenarios → single/multi-hop questions),
  and their risks (document wording, wrong references, poor coverage). Kept 4 of 12.
- Windows gotchas: piping output uses cp1252 (`-X utf8` fixes it); async clients across several `asyncio.run()`
  calls give "Event loop is closed".

**Interview line:** "I evaluated answers with RAGAS and a separate judge model, but read the verdicts by hand. That
caught the judge's own errors and a real wrong answer from user feedback, which I traced to a vocabulary mismatch,
fixed by moving from 3 to 5 chunks, and locked in with a pytest retrieval gate."


## Milestone 10b: cost and speed

Topics to practise:
- Structured outputs: strict json_schema and constrained decoding; why it can still fail; measuring the
  valid-JSON rate per model before trusting it.
- Model routing and cascades: a small model for a fixed choice (route), a stronger model for the answer,
  a fallback on failure; deciding by reading answers, not only judge averages.
- Small models: good at classification, worse at free-text rewriting (lost key details).
- Caching: exact vs semantic; cache keys; invalidation by content hash; what never to cache (live stock);
  the similarity trap (0.995 for 0.5 mg vs 0.25 mg).
- Streaming: progress events vs token streaming when outputs must be validated first.
- Latency: median vs p90 and max; time outside the model (network, queueing, retries); cost per 1,000 queries.
- LLM-as-judge limits: daily token caps, judge errors, same-family judge bias.

Interview line: "I cut p90 latency from 9.9 s to 2.3 s and cost by about a third by diagnosing strict-JSON
failures, moving routing to a smaller model and adding a checked cascade - and I rejected two cheaper changes
because the golden set showed they hurt retrieval or answer quality."