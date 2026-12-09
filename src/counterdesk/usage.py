"""Milestone 10b: a per-question record of every model call and timed step, for cost and speed numbers.

Off unless started: an eval script calls start(), runs one question, then take(). The app never reads
it, so normal use costs nothing. Not thread-safe: one question at a time (fine for evals).
"""
_calls: list[dict] | None = None


def start() -> None:
    global _calls
    _calls = []


def take() -> list[dict]:
    """Return what was recorded since start() and switch recording off."""
    global _calls
    out, _calls = _calls or [], None
    return out


def _detail(obj, group: str, field: str) -> int:
    details = getattr(obj, group, None)
    return int(getattr(details, field, 0) or 0) if details is not None else 0


def record(step: str, model: str | None, usage, seconds: float, attempt: int = 1, ok: bool = True,
           error: str = "") -> None:
    """One model call (usage = the API's usage object, or None for a failed call or a step with no model)."""
    if _calls is None:
        return
    _calls.append({
        "step": step, "model": model, "attempt": attempt, "ok": ok, "seconds": round(seconds, 3),
        "input": getattr(usage, "prompt_tokens", 0) or 0,
        "output": getattr(usage, "completion_tokens", 0) or 0,
        # hidden reasoning is still generated and billed as output; cached = prompt-cache hits
        "reasoning": _detail(usage, "completion_tokens_details", "reasoning_tokens"),
        "cached": _detail(usage, "prompt_tokens_details", "cached_tokens"),
        "server_seconds": getattr(usage, "total_time", None),  # Groq's own timing, without the network
        "error": error,
    })


def record_step(step: str, seconds: float) -> None:
    """Timed work with no model call (e.g. retrieval)."""
    record(step, None, None, seconds)