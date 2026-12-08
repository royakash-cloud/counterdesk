"""Milestone 10: judge saved CounterDesk answers with RAGAS (judge: gpt-oss-120b on Groq).

Reads an answers file from evals/run_answers.py and scores each answer. Metrics (pick with --metrics):
  faithfulness  is every claim in the answer supported by the retrieved chunks?      (2 judge calls)
  relevancy     does the answer address the question? (3 judge calls + embeddings)
  precision     were the retrieved chunks useful for the reference answer?           (1 call per chunk)
  recall        are the reference answer's facts in the retrieved chunks?            (1 judge call)
Every judge call's output (claims, verdicts, reasons) is saved, so verdicts can be read by hand.

Run:  uv run python evals\\eval_answers.py --metrics faithfulness,relevancy
      uv run python evals\\eval_answers.py --metrics precision,recall --answers evals\\results\\answers_<date>_<label>.json
      uv run python evals\\eval_answers.py --limit 2          # quick check before a full run
      uv run python evals\\eval_answers.py --ids q02,q04       # re-score some answers, merged into the saved file
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from datetime import date

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from counterdesk.knowledge import PROJECT_ROOT

load_dotenv()
RESULTS = PROJECT_ROOT / "evals" / "results"
JUDGE_MODEL = os.getenv("COUNTERDESK_JUDGE_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# gpt-oss reasons before answering; with RAGAS's default max_tokens (1024) long verdicts were cut off
# ("IncompleteOutputException"). Low reasoning effort + 4096 tokens fixed that; 3 tries for bad JSON.
JUDGE_SETTINGS = {"max_tokens": 4096, "reasoning_effort": "low", "max_retries": 3}
ALL_METRICS = ("faithfulness", "relevancy", "precision", "recall")


class RecordingLLM(InstructorBaseRagasLLM):
    """Wraps the judge so every structured output (claims, verdicts, reasons) is kept for reading."""

    def __init__(self, inner: InstructorBaseRagasLLM):
        self.inner = inner
        self.log: list[dict] = []

    def generate(self, prompt, response_model):
        out = self.inner.generate(prompt, response_model)
        self.log.append({"step": response_model.__name__, "output": out.model_dump()})
        return out

    async def agenerate(self, prompt, response_model):
        out = await self.inner.agenerate(prompt, response_model)
        self.log.append({"step": response_model.__name__, "output": out.model_dump()})
        return out


def build_judge(mode: str | None):
    client = AsyncOpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=GROQ_BASE_URL,
                         max_retries=8)  # waits and retries on 429 (8K tokens/min on the free tier)
    kwargs = {}
    if mode:
        import instructor
        kwargs["mode"] = {"json": instructor.Mode.JSON, "tools": instructor.Mode.TOOLS}[mode]
    return llm_factory(JUDGE_MODEL, provider="openai", client=client, **kwargs, **JUDGE_SETTINGS)


def build_embeddings():
    return HuggingFaceEmbeddings(model=EMBED_MODEL)


def latest_answers():
    files = sorted(RESULTS.glob("answers_*.json"))
    if not files:
        sys.exit("No answers file found. Run evals\\run_answers.py first.")
    return files[-1]


async def score_record(rec: dict, metrics: list[str], judge: RecordingLLM, embeddings) -> dict:
    out = {"id": rec["id"], "status": rec["status"], "scores": {}, "errors": {}, "judge": {}}
    answered = rec["status"] in ("ok", "invalid_citation")
    for name in metrics:
        if name in ("faithfulness", "relevancy") and not answered:
            out["scores"][name] = None  # "Not covered" has no claims to check
            continue
        judge.log = []
        try:
            if name == "faithfulness":
                r = await Faithfulness(llm=judge).ascore(
                    user_input=rec["question"], response=rec["response"], retrieved_contexts=rec["contexts"])
            elif name == "relevancy":
                # The standalone English question: embeddings can't compare Banglish fairly.
                r = await AnswerRelevancy(llm=judge, embeddings=embeddings).ascore(
                    user_input=rec["search_query"], response=rec["response"])
            elif name == "precision":
                r = await ContextPrecision(llm=judge).ascore(
                    user_input=rec["question"], reference=rec["reference"], retrieved_contexts=rec["contexts"])
            else:
                r = await ContextRecall(llm=judge).ascore(
                    user_input=rec["question"], retrieved_contexts=rec["contexts"], reference=rec["reference"])
            out["scores"][name] = round(float(r.value), 3) if r.value is not None else None
        except Exception as e:
            out["scores"][name] = None
            out["errors"][name] = f"{type(e).__name__}: {str(e)[:300]}"
        out["judge"][name] = judge.log
    return out


async def run(args):
    path = args.answers or latest_answers()
    data = json.loads(open(path, encoding="utf-8").read())
    records = [r for r in data["records"] if r["response"] is not None]
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        records = [r for r in records if r["id"] in wanted]
    if args.limit:
        records = records[: args.limit]
    metrics = [m.strip() for m in args.metrics.split(",")]
    bad = [m for m in metrics if m not in ALL_METRICS]
    if bad:
        sys.exit(f"Unknown metric(s): {bad}. Choose from {ALL_METRICS}")

    judge = RecordingLLM(build_judge(args.mode))
    embeddings = build_embeddings() if "relevancy" in metrics else None
    print(f"Answers: {path}\nJudge: {JUDGE_MODEL}   metrics: {', '.join(metrics)}   records: {len(records)}\n")
    print(f"{'id':<5}" + "".join(f"{m:>14}" for m in metrics))

    results = []
    for i, rec in enumerate(records):
        start = time.perf_counter()
        res = await score_record(rec, metrics, judge, embeddings)
        res["seconds"] = round(time.perf_counter() - start, 1)
        results.append(res)
        cells = "".join(f"{('-' if res['scores'][m] is None else f'{res['scores'][m]:.3f}'):>14}" for m in metrics)
        print(f"{rec['id']:<5}{cells}   {res['seconds']}s" + ("   ERROR: " + "; ".join(res["errors"].values()) if res["errors"] else ""))
        if i < len(records) - 1:
            await asyncio.sleep(args.pause)

    tag = "-".join(metrics)
    out = RESULTS / f"answer_eval_{date.today().isoformat()}_{data['label']}_{tag}.json"
    if args.ids and out.exists():  # merge the re-scored answers into the earlier full run
        earlier = json.loads(out.read_text(encoding="utf-8"))["results"]
        new_by_id = {r["id"]: r for r in results}
        results = [new_by_id.get(r["id"], r) for r in earlier] + [r for r in results if r["id"] not in {e["id"] for e in earlier}]
        print(f"\nMerged {len(new_by_id)} re-scored answer(s) into {out.name}")

    summary = {}
    for m in metrics:
        vals = [r["scores"][m] for r in results if r["scores"].get(m) is not None]
        summary[m] = {"mean": round(statistics.mean(vals), 3) if vals else None, "n": len(vals),
                      "errors": sum(1 for r in results if m in r["errors"])}
    print("\nMeans: " + "   ".join(f"{m} {s['mean']} (n={s['n']}, errors {s['errors']})" for m, s in summary.items()))
    low = [(r["id"], m, r["scores"][m]) for r in results for m in metrics
           if r["scores"].get(m) is not None and r["scores"][m] < 0.8]
    if low:
        print("Below 0.8 (read these verdicts): " + ", ".join(f"{i} {m}={v}" for i, m, v in low))

    payload = {"answers_file": str(path), "answers_label": data["label"], "top_k": data.get("top_k"),
               "judge": JUDGE_MODEL, "judge_settings": JUDGE_SETTINGS, "metrics": metrics,
               "summary": summary, "results": results}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", help="answers_<date>_<label>.json (default: the latest)")
    parser.add_argument("--metrics", default="faithfulness,relevancy", help=f"comma list from {ALL_METRICS}")
    parser.add_argument("--limit", type=int, help="only the first N answers (quick check)")
    parser.add_argument("--ids", help="comma list of answer ids to (re)score, e.g. q02,q04")
    parser.add_argument("--pause", type=float, default=8.0, help="seconds between answers (rate limits)")
    parser.add_argument("--mode", choices=["json", "tools"], help="structured-output mode for the judge")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()