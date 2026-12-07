"""Milestone 4b, part 1: conversation memory in plain Python (no LangGraph, no retrieval).

The model gets SOP-02 and SOP-03 pasted into the system message, so the test is only about memory.
Every turn resends the whole history; token usage is printed so you can watch it grow.

Run:
    uv run python scripts\\chat_loop.py              # scripted chat, full history
    uv run python scripts\\chat_loop.py --trim 6     # scripted chat, keep only the last 6 earlier messages
    uv run python scripts\\chat_loop.py --interactive [--trim 6]
"""
import argparse
import re

from counterdesk.answer import MODEL, get_client
from counterdesk.knowledge import load_sop, split_sop

DEMO_SOPS = ("SOP-02", "SOP-03")

SCRIPT = [
    "A customer wants a cheaper brand instead of the one on the prescription. Can I swap it?",
    "and if it's alprazolam?",
    "the senior pharmacist is out today",
    "he is a regular customer, we know him well",
    "so what exactly do I tell him?",
    "which SOP sections did you use for all of this, from my first question?",
]


def system_message() -> dict:
    chunks = [c for c in split_sop(load_sop()) if c["sop_id"] in DEMO_SOPS]
    sops = "\n\n".join(f"[{c['id']}] {c['title']}\n{c['text']}" for c in chunks)
    content = (
        "You are CounterDesk, an assistant for pharmacy counter staff.\n"
        "Answer ONLY from the SOP sections below, in at most 3 short sentences, and cite section ids.\n"
        "If the SOPs don't cover it, say so.\n\n" + sops
    )
    return {"role": "system", "content": content}


def strip_think(text: str) -> str:
    """Remove any <think>...</think> block, in case reasoning leaks into the content."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def build_request(system: dict, history: list[dict], question: str, trim: int) -> list[dict]:
    """System message + earlier messages (all, or only the last `trim`) + the new question."""
    earlier = history[-trim:] if trim else history
    return [system, *earlier, {"role": "user", "content": question}]


def ask(messages: list[dict]):
    return get_client().chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.2,
        max_tokens=400,
        reasoning_format="hidden",  # only the final answer in content (Groq reasoning docs)
    )


def run(questions, trim: int):
    system = system_message()
    history: list[dict] = []
    label = f"trim to last {trim} earlier messages" if trim else "full history"
    print(f"Model: {MODEL}   memory: {label}\n")

    for turn, question in enumerate(questions, start=1):
        messages = build_request(system, history, question, trim)
        response = ask(messages)
        reply = strip_think(response.choices[0].message.content)
        u = response.usage

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": reply})

        print(f"--- turn {turn}   messages sent: {len(messages)}   "
              f"prompt tokens: {u.prompt_tokens}   completion tokens: {u.completion_tokens}")
        print(f"STAFF: {question}")
        print(f"BOT:   {reply}\n")


def interactive():
    while True:
        q = input("STAFF (empty line to stop): ").strip()
        if not q:
            return
        yield q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trim", type=int, default=0, help="keep only the last N earlier messages (0 = all)")
    parser.add_argument("--interactive", action="store_true", help="type your own questions")
    args = parser.parse_args()
    run(interactive() if args.interactive else SCRIPT, args.trim)


if __name__ == "__main__":
    main()