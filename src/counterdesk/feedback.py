"""Milestone 10: staff feedback (thumbs up/down) on answers.

Each rating goes two places:
  1. Langfuse: a BOOLEAN score "staff_feedback" on the answer's trace (1 = helpful, 0 = not helpful),
     so feedback sits next to the trace that produced the answer.
  2. data/feedback.jsonl (git-ignored): a local log, so thumbs-down questions can be turned into
     new golden-set candidates (scripts/feedback_to_golden.py).
Comments are masked (names, phone numbers) before they go anywhere.
"""
import json
from datetime import datetime, timezone

from counterdesk.knowledge import PROJECT_ROOT
from counterdesk.tracing import langfuse, mask_text

FEEDBACK_LOG = PROJECT_ROOT / "data" / "feedback.jsonl"
SCORE_NAME = "staff_feedback"


def record_feedback(state: dict, helpful: bool, comment: str = "") -> dict:
    """Send one rating for an answered turn (the dict returned by graph.ask)."""
    # Mask the question first: names it introduces ("customer Ramesh Sen") are then remembered,
    # so the same name in the comment ("wrong for Ramesh") is masked too.
    question = mask_text(state["question"])
    comment = mask_text(comment.strip())
    trace_id = state.get("trace_id")
    if trace_id:
        langfuse.create_score(
            name=SCORE_NAME, value=1 if helpful else 0, data_type="BOOLEAN",
            trace_id=trace_id, comment=comment or None,
        )
    entry = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "helpful": helpful,
        "comment": comment,
        "question": question,
        "search_query": mask_text(state.get("search_query", "")),
        "status": state.get("status"),
        "route": state.get("route"),
        "retrieved": [c["id"] for c in state.get("chunks", [])],
        "citations": (state.get("answer") or {}).get("citations", []),
        "reply": mask_text(state.get("reply", "")),
        "trace_id": trace_id,
    }
    FEEDBACK_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry