"""Milestone 10: a small staff chat in the terminal, with thumbs up/down after each answer.

One conversation (one thread, one Langfuse session) per run. After each answer:
  y = helpful, n = not helpful (then an optional comment), Enter = skip.
Run:  uv run python scripts\\chat_cli.py
"""
import uuid

from counterdesk.feedback import record_feedback
from counterdesk.graph import ask
from counterdesk.tracing import langfuse


def main():
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    print(f"CounterDesk (session {thread_id}). Empty question to quit.\n")
    try:
        while True:
            question = input("STAFF: ").strip()
            if not question:
                break
            state = ask(question, thread_id=thread_id)
            print(f"\nCOUNTERDESK:\n{state['reply']}\n")
            rating = input("Helpful? [y/n, Enter to skip]: ").strip().lower()
            if rating in ("y", "n"):
                comment = input("Comment (optional): ") if rating == "n" else ""
                record_feedback(state, helpful=(rating == "y"), comment=comment)
                print("Feedback saved.\n")
            else:
                print()
    finally:
        langfuse.flush()


if __name__ == "__main__":
    main()