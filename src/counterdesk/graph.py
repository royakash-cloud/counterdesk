"""The answer flow as a LangGraph graph, with conversation memory (Milestones 4 and 4b).

[rewrite_question] -> retrieve -> check_relevance -> generate -> deliver
                                         |              |---> escalate     (SOP needs the pharmacist, or a check failed)
                                         |              '---> not_covered  (model found no answer in the chunks)
                                         '---> not_covered                 (best score below the relevance threshold)

Memory: every turn adds the staff message and the reply to `messages`. A checkpointer saves the
state per thread_id, so each staff session keeps its own history. rewrite_question (optional)
turns a follow-up like "and if it's alprazolam?" into a standalone question before retrieval.
"""
import re
import uuid
from functools import lru_cache
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from counterdesk.answer import MODEL, generate_answer, get_client
from counterdesk.vectorstore import search

TOP_K = 3
RELEVANCE_THRESHOLD = 0.25  # from the 3b baseline, see evals/retrieval_comparison.md
NOT_COVERED_REPLY = "Not covered in the SOPs. Please ask the senior pharmacist."
REWRITE_HISTORY = 6         # earlier messages the rewriter sees

REWRITE_PROMPT = """You rewrite a pharmacy staff member's latest message into one standalone question \
for searching the shop's SOPs.
Use the earlier conversation only to fill in what the latest message refers to (the medicine, the situation).
Do not answer it. Do not add facts. Return only the rewritten question, in English."""


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # whole conversation, kept per thread
    question: str           # this turn's staff message, as typed
    search_query: str       # standalone question used for retrieval and answering
    chunks: list[dict]
    best_score: float
    relevant: bool
    status: str             # ok / not_covered / invalid_citation / model_error
    answer: dict | None     # Answer as a plain dict: answer, citations, needs_pharmacist
    bad_citations: list[str]
    tokens: int
    attempts: int           # answer-model calls used (retries on json_validate_failed)
    error: str              # model error text, empty when fine
    handover_reason: str
    reply: str              # the text staff see
    path: list[str]         # nodes visited this turn


def new_turn(question: str) -> dict:
    """Input for one turn. Resets every per-turn field so nothing leaks from the previous turn."""
    return {
        "messages": [HumanMessage(question)],
        "question": question, "search_query": question,
        "chunks": [], "best_score": 0.0, "relevant": False,
        "status": "", "answer": None, "bad_citations": [], "tokens": 0, "attempts": 0, "error": "",
        "handover_reason": "", "reply": "", "path": [],
    }


def visited(state: State, node: str) -> list[str]:
    return [*state.get("path", []), node]


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


# ---------- nodes ----------

def rewrite_question(state: State) -> dict:
    earlier = state["messages"][:-1][-REWRITE_HISTORY:]
    if not earlier:  # first message in the thread: nothing to resolve
        return {"search_query": state["question"], "path": visited(state, "rewrite_question")}

    lines = []
    for m in earlier:
        who = "STAFF" if m.type == "human" else "COUNTERDESK"
        text = m.content.split("\n\nHAND OVER")[0]  # skip the hand-over block
        lines.append(f"{who}: {text}")
    user = "Conversation so far:\n" + "\n".join(lines) + f"\n\nLatest message: {state['question']}"

    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": user}],
        temperature=0.0,
        max_tokens=100,
        reasoning_format="hidden",
    )
    query = strip_think(response.choices[0].message.content).strip('"') or state["question"]
    return {
        "search_query": query,
        "tokens": state.get("tokens", 0) + response.usage.total_tokens,
        "path": visited(state, "rewrite_question"),
    }


def retrieve(state: State) -> dict:
    chunks = search(state["search_query"], TOP_K)
    best = chunks[0]["score"] if chunks else 0.0
    return {"chunks": chunks, "best_score": best, "path": visited(state, "retrieve")}


def check_relevance(state: State) -> dict:
    return {"relevant": state["best_score"] >= RELEVANCE_THRESHOLD, "path": visited(state, "check_relevance")}


def generate(state: State) -> dict:
    result = generate_answer(state["search_query"], state["chunks"])
    answer = result["answer"].model_dump() if result["answer"] else None
    return {
        "status": result["status"],
        "answer": answer,
        "bad_citations": result["bad_citations"],
        "tokens": state.get("tokens", 0) + result["tokens"],
        "attempts": result["attempts"],
        "error": result["error"] or "",
        "path": visited(state, "generate"),
    }


def deliver(state: State) -> dict:
    a = state["answer"]
    reply = f"{a['answer']}\nSources: {', '.join(a['citations'])}"
    return {"reply": reply, "messages": [AIMessage(reply)], "path": visited(state, "deliver")}


def escalate(state: State) -> dict:
    """Hand-over message in the SOP-08 §7 shape: request, what was checked, exact reason."""
    status = state["status"]
    a = state.get("answer")
    searched = ", ".join(c["id"] for c in state["chunks"])
    if status == "ok":
        cited = ", ".join(a["citations"])
        reason = f"The SOPs require the senior pharmacist ({cited})."
        checked = f"CounterDesk searched {searched}; answer based on {cited}."
    elif status == "invalid_citation":
        reason = "CounterDesk's answer cited sections it was not given, so it was not shown."
        checked = f"CounterDesk searched {searched}; no checked answer."
    else:  # model_error
        reason = "CounterDesk could not produce a valid answer."
        checked = f"CounterDesk searched {searched}; no checked answer."

    request = state["question"]
    if state["search_query"] != state["question"]:
        request += f"\nUnderstood as: {state['search_query']}"

    parts = []
    if status == "ok":
        parts.append(f"{a['answer']}\nSources: {', '.join(a['citations'])}\n")
    parts.append(
        "HAND OVER TO THE SENIOR PHARMACIST\n"
        f"Request: {request}\n"
        f"Checked: {checked}\n"
        f"Reason: {reason}\n"
        "If a customer is waiting, ask them to wait or offer a callback. "
        "Do not give a provisional answer while waiting."
    )
    reply = "\n".join(parts)
    return {"handover_reason": reason, "reply": reply, "messages": [AIMessage(reply)],
            "path": visited(state, "escalate")}


def not_covered(state: State) -> dict:
    return {"status": "not_covered", "reply": NOT_COVERED_REPLY,
            "messages": [AIMessage(NOT_COVERED_REPLY)], "path": visited(state, "not_covered")}


# ---------- routing ----------

def route_after_check(state: State) -> str:
    return "generate" if state["relevant"] else "not_covered"


def route_after_generate(state: State) -> str:
    status = state["status"]
    if status == "not_covered":
        return "not_covered"
    if status in ("invalid_citation", "model_error"):
        return "escalate"  # when in doubt, hand over (SOP-08 §1)
    return "escalate" if state["answer"]["needs_pharmacist"] else "deliver"


# ---------- build ----------

@lru_cache(maxsize=2)
def get_graph(rewrite: bool = True):
    """Compiled graph with an in-memory checkpointer. rewrite=False skips rewrite_question."""
    g = StateGraph(State)
    if rewrite:
        g.add_node("rewrite_question", rewrite_question)
    g.add_node("retrieve", retrieve)
    g.add_node("check_relevance", check_relevance)
    g.add_node("generate", generate)
    g.add_node("deliver", deliver)
    g.add_node("escalate", escalate)
    g.add_node("not_covered", not_covered)

    if rewrite:
        g.add_edge(START, "rewrite_question")
        g.add_edge("rewrite_question", "retrieve")
    else:
        g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "check_relevance")
    g.add_conditional_edges("check_relevance", route_after_check, ["generate", "not_covered"])
    g.add_conditional_edges("generate", route_after_generate, ["deliver", "escalate", "not_covered"])
    for node in ("deliver", "escalate", "not_covered"):
        g.add_edge(node, END)
    return g.compile(checkpointer=MemorySaver())


def ask(question: str, thread_id: str | None = None, rewrite: bool = True) -> State:
    """Run one turn. Same thread_id = same conversation. No thread_id = a fresh one-off conversation."""
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    return get_graph(rewrite).invoke(new_turn(question), config)