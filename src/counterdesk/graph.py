"""Milestone 4: the answer flow as a LangGraph graph.

retrieve -> check_relevance -> generate -> deliver
                     |              |---> escalate     (SOP needs the pharmacist, or the answer failed a check)
                     |              '---> not_covered  (model found no answer in the chunks)
                     '---> not_covered                 (best score below the relevance threshold)
"""
import operator
from functools import lru_cache
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from counterdesk.answer import generate_answer
from counterdesk.vectorstore import search

TOP_K = 3
RELEVANCE_THRESHOLD = 0.25  # from the 3b baseline, see evals/retrieval_comparison.md
NOT_COVERED_REPLY = "Not covered in the SOPs. Please ask the senior pharmacist."


class State(TypedDict, total=False):
    question: str
    chunks: list[dict]
    best_score: float
    relevant: bool
    status: str             # ok / not_covered / invalid_citation / model_error
    answer: dict | None     # Answer as a plain dict: answer, citations, needs_pharmacist
    bad_citations: list[str]
    tokens: int
    handover_reason: str
    reply: str              # the text staff see
    path: Annotated[list[str], operator.add]  # each node appends its name


# ---------- nodes ----------

def retrieve(state: State) -> dict:
    chunks = search(state["question"], TOP_K)
    best = chunks[0]["score"] if chunks else 0.0
    return {"chunks": chunks, "best_score": best, "path": ["retrieve"]}


def check_relevance(state: State) -> dict:
    return {"relevant": state["best_score"] >= RELEVANCE_THRESHOLD, "path": ["check_relevance"]}


def generate(state: State) -> dict:
    result = generate_answer(state["question"], state["chunks"])
    answer = result["answer"].model_dump() if result["answer"] else None
    return {
        "status": result["status"],
        "answer": answer,
        "bad_citations": result["bad_citations"],
        "tokens": result["tokens"],
        "path": ["generate"],
    }


def deliver(state: State) -> dict:
    a = state["answer"]
    reply = f"{a['answer']}\nSources: {', '.join(a['citations'])}"
    return {"reply": reply, "path": ["deliver"]}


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

    parts = []
    if status == "ok":
        parts.append(f"{a['answer']}\nSources: {', '.join(a['citations'])}\n")
    parts.append(
        "HAND OVER TO THE SENIOR PHARMACIST\n"
        f"Request: {state['question']}\n"
        f"Checked: {checked}\n"
        f"Reason: {reason}\n"
        "If a customer is waiting, ask them to wait or offer a callback. "
        "Do not give a provisional answer while waiting."
    )
    return {"handover_reason": reason, "reply": "\n".join(parts), "path": ["escalate"]}


def not_covered(state: State) -> dict:
    return {"status": "not_covered", "reply": NOT_COVERED_REPLY, "path": ["not_covered"]}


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

@lru_cache(maxsize=1)
def get_graph():
    g = StateGraph(State)
    g.add_node("retrieve", retrieve)
    g.add_node("check_relevance", check_relevance)
    g.add_node("generate", generate)
    g.add_node("deliver", deliver)
    g.add_node("escalate", escalate)
    g.add_node("not_covered", not_covered)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "check_relevance")
    g.add_conditional_edges("check_relevance", route_after_check, ["generate", "not_covered"])
    g.add_conditional_edges("generate", route_after_generate, ["deliver", "escalate", "not_covered"])
    for node in ("deliver", "escalate", "not_covered"):
        g.add_edge(node, END)
    return g.compile()


def ask(question: str) -> State:
    """Run one question through the graph and return the final state."""
    return get_graph().invoke({"question": question, "path": []})