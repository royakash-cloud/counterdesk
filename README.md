# CounterDesk

A staff-facing pharmacy assistant: counter staff ask a question in plain English, Bengali-English (Banglish) or with typos, and CounterDesk answers **only from the shop's SOPs**, cites the sections, and hands over to the senior pharmacist when the SOPs require it. It can also look up a (fictional) stock list.

**Live demo:** https://counterdesk.onrender.com
*(Free hosting: the first visit after 15 idle minutes takes up to a minute to wake up.)*

> All SOPs and stock data are **fictional**. This is a portfolio project, not a medical tool. Do not enter real patient details.

Built end to end with Claude as a coding assistant (design, code, evaluation and deployment), with every change measured against a hand-made golden set.

## What it does

- **SOP answers with citations**: e.g. *"Can I sell a strip that expires in two months?"* → *"No... remove it from sale..."* with `SOP-05 §3`.
- **Hand-over to the senior pharmacist** when the SOP says so (alprazolam supply, dispensing errors, red-flag symptoms).
- **"Not covered in the SOPs"** for questions outside the SOPs, instead of guessing.
- **Stock lookup** on a fictional stock list (via an MCP tool), including near-expiry batches that must not be sold.
- **Conversation memory** within a browser tab, so follow-up questions keep context.

## How it works

```mermaid
flowchart LR
    Q[Staff question] --> RW[Rewrite to a standalone question<br/>qwen3.8-27b]
    RW --> RT{Route<br/>gpt-oss-20b}
    RT -- stock --> ST[Stock tool<br/>FastMCP, fictional CSV]
    RT -- sop --> HY[Hybrid search<br/>MiniLM ONNX + BM25, RRF, top 5]
    HY --> RG{Relevance gate<br/>best cosine >= 0.25}
    RG -- no --> NC[Not covered]
    RG -- yes --> AN[Answer: strict JSON<br/>qwen first, gpt-oss-20b fallback]
    AN --> CK[Code checks: citations exist,<br/>no CJK text, not cut off]
    CK --> OUT[Answer + sources<br/>+ hand-over if required]
```

| Part | Choice |
|---|---|
| Orchestration | LangGraph (rewrite, route, retrieve, relevance check, generate, deliver / escalate / not covered) |
| Retrieval | Chroma + BM25, reciprocal rank fusion; `all-MiniLM-L6-v2` embeddings run through ONNX (fastembed), no torch |
| Models (Groq) | qwen3.8-27b for rewrite and answers; gpt-oss-20b for routing and as the answer fallback; gpt-oss-120b as the eval judge only |
| Web | FastAPI, server-sent events for live progress, plain HTML/JS page |
| Observability | Langfuse tracing with masking |
| Delivery | Docker, GitHub Actions CI, Render (free tier) |

## Evaluation

All numbers come from scripts in `evals/` with results saved in `evals/results/`.

**Retrieval** (26 golden questions: normal, Banglish, exact terms, typos, 3 off-topic)

| Setup | hit@5 | MRR@10 |
|---|---|---|
| Hybrid search (the CI gate) | 0.957 | 0.837 |
| Hybrid + query rewrite (the app) | 1.000 | 0.917 |

**Answers** (21 golden questions): judged with RAGAS faithfulness / relevancy (gpt-oss-120b), **and read by hand**. About half of the judge's "unsupported claim" verdicts turned out to be judge errors, so decisions were made by reading answers, with judge scores as a second signal.

**Cost and speed** (21 questions through the full app, details in [`evals/cost_speed.md`](evals/cost_speed.md))

| | Before | After |
|---|---|---|
| p90 / max latency | 9.89 s / 15.72 s | 2.30 s / 3.56 s |
| Model errors | 1 | 0 |
| Cost per 1,000 questions | $1.11 | $0.76 |
| Repeated question (exact cache) | 1-2 s | under 0.1 s |
| First progress shown | at the end | ~0.2 s |
| Server memory | | 137 MB (local measurement) |

**Tried and rejected, with evidence:** query rewrite on the small model (hit@5 1.000 → 0.957), the fallback at higher reasoning effort (fixed one answer, broke two), gpt-oss-20b as the only answer model (reliable but dropped SOP steps), and a semantic cache (questions with *different* correct answers, e.g. alprazolam 0.5 mg vs 0.25 mg, scored 0.995 similarity).

## Guardrails

- **Grounding:** answers only from retrieved SOP sections; citations are checked in code; off-topic questions get "Not covered".
- **Output checks:** strict JSON schema; retry on Chinese/Japanese/Korean text or cut-off sentences; a fallback model when the main model's JSON fails.
- **Hand-over:** answers that need the senior pharmacist show a hand-over block.
- **Web edge:** 1-500 character questions; per-visitor and site-wide daily limits (protects the free model quota); no API docs pages; no CORS; strict Content-Security-Policy and security headers; errors reveal nothing; page text is never rendered as HTML.
- **Secrets:** the API key lives only in the host's settings; `.env` is never committed or copied into the image; CI scans the whole git history with gitleaks.
- **Cache safety:** exact-match only; stock levels are never cached; editing the SOPs clears the cache.

## Known limitations

- Fictional SOPs and stock; not validated for real pharmacy use.
- When the fallback model answers (about 1 in 3 questions), it can drop steps; once it turned "do not accept unless approved" into "get approval, then accept" (still handed over to the senior pharmacist). Logged in [`evals/failures.md`](evals/failures.md).
- Symptom questions (e.g. "medicine for fever") get "Not covered" rather than citing the SOP's hand-over rule.
- The off-topic threshold margin is small (0.002 on the golden set); more off-topic test questions are needed.
- Rate limits and cache are in memory: they reset when the free server restarts.

## Run it locally

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and a free [Groq](https://console.groq.com) API key.

```bash
uv sync
echo GROQ_API_KEY=your_key > .env          # never commit this file
uv run python -c "from counterdesk.vectorstore import build_collection; build_collection()"
uv run uvicorn counterdesk.api:app --reload  # open http://127.0.0.1:8000
```

Tests (no API key needed): `uv run pytest -q`

## Repository map

| Path | What |
|---|---|
| `src/counterdesk/` | the app: graph, retrieval, answer checks, cache, stock tool, API, page |
| `data/` | fictional SOPs and stock list |
| `evals/` | golden sets, eval scripts, results, write-ups (`cost_speed.md`, `failures.md`) |
| `scripts/` | diagnostics behind each decision |
| `tests/` | unit tests and the retrieval regression gate |
| `docs/` | interview notes and the graph diagram |