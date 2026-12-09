"""Query rewriting for retrieval (Milestone 7 fix candidate).

Turns any staff message - Banglish, typos, vague wording, or a follow-up - into one clear English
question before searching. Measured against the 3b golden set before it goes into the graph.
"""
import re
import time

from counterdesk import usage
from counterdesk.answer import MODEL, get_client
from counterdesk.tracing import langfuse

SEARCH_REWRITE_PROMPT = """You turn a pharmacy staff member's message into one clear, standalone question \
in English, for searching the shop's SOPs.
- Translate Bengali or Banglish words into English and fix spelling mistakes.
- If there is earlier conversation, use it only to fill in what the message refers to.
- Keep medicine names, strengths, quantities and time periods exactly as given.
- Do not answer the question. Do not add facts that are not in the message.
Return only the question."""


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def rewrite_for_search(question: str, history_lines: list[str] | None = None) -> tuple[str, int]:
    """Return (standalone English question, tokens used). Falls back to the original on empty output."""
    user = ""
    if history_lines:
        user += "Conversation so far:\n" + "\n".join(history_lines) + "\n\n"
    user += f"Message: {question}"
    messages = [{"role": "system", "content": SEARCH_REWRITE_PROMPT}, {"role": "user", "content": user}]

    with langfuse.start_as_current_observation(
        as_type="generation", name="llm.rewrite", model=MODEL, input=messages,
        model_parameters={"temperature": 0.0, "max_tokens": 100},
    ) as gen:
        started = time.perf_counter()
        response = get_client().chat.completions.create(
            model=MODEL, messages=messages, temperature=0.0, max_tokens=100, reasoning_format="hidden",
        )
        u = response.usage
        usage.record("rewrite", MODEL, u, time.perf_counter() - started)
        gen.update(output=response.choices[0].message.content,
                   usage_details={"input": u.prompt_tokens, "output": u.completion_tokens})

    query = strip_think(response.choices[0].message.content).strip().strip('"') or question
    return query, u.total_tokens