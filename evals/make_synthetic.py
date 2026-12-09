"""Milestone 10: RAGAS synthetic test set from two SOPs, for reading by hand (never used unread).

RAGAS builds a small knowledge graph from the § chunks (per chunk: summary, quality filter, themes,
named entities = about 4 LLM calls each), then writes questions with reference answers. The generator
is gpt-oss-120b, not the model that answers (qwen), so the questions are not written in CounterDesk's
own style. Output: evals/results/synthetic_<date>_<sops>.json with keep/note fields to fill in by hand.
Questions you keep get labelled and moved into the golden sets the same way as feedback candidates.

Run:  uv run python -X utf8 evals\\make_synthetic.py                      # SOP-05 and SOP-06, 10 questions
      uv run python -X utf8 evals\\make_synthetic.py --sops SOP-04,SOP-07 --size 10
Cost: about 60-80 judge-model calls (well under the 200K tokens/day free limit); takes ~10-15 minutes.
"""
import argparse
import json
import os
import time
from datetime import date

from dotenv import load_dotenv
from openai import OpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.run_config import RunConfig
from ragas.testset import TestsetGenerator

from counterdesk.knowledge import PROJECT_ROOT, load_sop, prepare_embedding_texts, split_sop

load_dotenv()
RESULTS = PROJECT_ROOT / "evals" / "results"
GEN_MODEL = os.getenv("COUNTERDESK_JUDGE_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_SETTINGS = {"max_tokens": 4096, "reasoning_effort": "low", "max_retries": 3}  # same fixes as the judge
LLM_CONTEXT = ("The questions are asked by junior staff at the counter of a small Indian retail pharmacy, "
               "about the shop's own standard operating procedures (SOPs).")


def build_llm():
    # Sync client on purpose: RAGAS runs each graph-building stage in its own asyncio.run(), so an async
    # client's pooled connections outlive their event loop -> "Event loop is closed" on Windows.
    # A sync client is not tied to any loop; calls just run one at a time.
    client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=GROQ_BASE_URL, max_retries=8)
    return llm_factory(GEN_MODEL, provider="openai", client=client, **GEN_SETTINGS)


def build_embeddings():
    return HuggingFaceEmbeddings(model=EMBED_MODEL)


def chunks_for(sop_ids: list[str]) -> tuple[list[dict], list[str]]:
    """The § chunks of the chosen SOPs, with the same 'SOP-id title | §n title' header the index uses."""
    chunks = [c for c in split_sop(load_sop()) if c["sop_id"] in sop_ids]
    return chunks, prepare_embedding_texts(chunks)


def source_ids(reference_contexts, chunks: list[dict], texts: list[str]) -> list[str]:
    """Which chunk(s) a generated question came from (RAGAS gives the text, not our id)."""
    ids = []
    for ctx in reference_contexts or []:
        for c, t in zip(chunks, texts):
            if c["text"] in ctx or ctx.strip() in t:
                ids.append(c["id"])
                break
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sops", default="SOP-05,SOP-06", help="comma list of SOP ids")
    parser.add_argument("--size", type=int, default=10, help="number of questions")
    parser.add_argument("--workers", type=int, default=2, help="parallel LLM calls (free tier: keep low)")
    args = parser.parse_args()

    sop_ids = [s.strip() for s in args.sops.split(",")]
    chunks, texts = chunks_for(sop_ids)
    if not chunks:
        raise SystemExit(f"No chunks found for {sop_ids}")
    print(f"Generator: {GEN_MODEL}   SOPs: {', '.join(sop_ids)}   chunks: {len(chunks)}   questions: {args.size}\n")

    generator = TestsetGenerator(llm=build_llm(), embedding_model=build_embeddings(), llm_context=LLM_CONTEXT)
    start = time.perf_counter()
    testset = generator.generate_with_chunks(
        texts, testset_size=args.size,
        run_config=RunConfig(max_workers=args.workers, timeout=300, max_retries=6, max_wait=60),
    )
    minutes = (time.perf_counter() - start) / 60

    rows = []
    for i, r in enumerate(testset.to_pandas().to_dict("records"), start=1):
        rows.append({
            "id": f"s{i:02d}",
            "question": r.get("user_input"),
            "reference": r.get("reference"),
            "source_chunks": source_ids(r.get("reference_contexts"), chunks, texts),
            "synthesizer": r.get("synthesizer_name"),
            "keep": None,   # fill in by hand: true / false
            "note": "",     # why: realistic? too easy? would staff ever ask this?
        })

    out = RESULTS / f"synthetic_{date.today().isoformat()}_{'-'.join(sop_ids)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"generator": GEN_MODEL, "sops": sop_ids, "minutes": round(minutes, 1),
                               "questions": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in rows:
        print(f"{r['id']}  [{r['synthesizer']}]  from: {', '.join(r['source_chunks']) or '?'}")
        print(f"     Q: {r['question']}")
        print(f"     A: {r['reference']}\n")
    print(f"{len(rows)} questions in {minutes:.1f} min. Saved: {out}")
    print("Read each one: would a junior staff member really ask this, in these words? Set keep/note in the file.")


if __name__ == "__main__":
    main()