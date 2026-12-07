"""Milestone 6: Langfuse tracing with personal details masked before anything leaves the app.

- mask_text() replaces phone numbers, emails and recognisable names with placeholders.
  A name found once (e.g. after "customer" or "Mrs.") is remembered and masked everywhere after,
  so it is still hidden when the model repeats it on its own ("Refer Ramesh Sen ...").
- The Langfuse client is created once with mask=mask, so every span input/output/metadata
  is masked at the source (inside this process, before export).
- Rule-based masking is a safety net, not a guarantee: a bare lowercase name in Banglish
  ("ramesh da") will not be caught. Staff should not type patient details at all.
- The Groq call still receives the unmasked question; masking protects the trace store only.
"""
import re
import threading
from typing import Any

from dotenv import load_dotenv
from langfuse import Langfuse, get_client, observe, propagate_attributes  # noqa: F401  (re-exported)

load_dotenv()

PHONE_CANDIDATE = re.compile(r"(?<![\w.])\+?\d[\d -]{8,}\d(?![\w.])")  # digit runs with spaces/hyphens
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
TITLED_NAME = re.compile(r"\b(Mr|Mrs|Ms|Miss|Dr|Shri|Smt)\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")
LEAD_NAME = re.compile(
    r"\b([Cc]ustomer|[Pp]atient|[Nn]ame is|[Nn]amed|[Cc]alled)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
)


def _phone(m: re.Match) -> str:
    """Mask a digit run only if it has 10+ digits (mobiles, landlines with STD code), not dates or quantities."""
    return "[PHONE]" if sum(ch.isdigit() for ch in m.group()) >= 10 else m.group()


MAX_REMEMBERED = 500
_seen_names: dict[str, None] = {}  # insertion-ordered set of names seen so far (in memory only)
_lock = threading.Lock()


def _remember(full_name: str) -> None:
    with _lock:
        for name in (full_name, *full_name.split()):
            if len(name) >= 3:
                _seen_names.pop(name, None)
                _seen_names[name] = None
        while len(_seen_names) > MAX_REMEMBERED:
            _seen_names.pop(next(iter(_seen_names)))


def _mask_seen_names(text: str) -> str:
    with _lock:
        names = sorted(_seen_names, key=len, reverse=True)
    if not names:
        return text
    pattern = r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b"
    return re.sub(pattern, "[NAME]", text)


def mask_text(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    text = PHONE_CANDIDATE.sub(_phone, text)
    for pattern in (TITLED_NAME, LEAD_NAME):
        for m in pattern.finditer(text):
            _remember(m.group(2))
    text = TITLED_NAME.sub(lambda m: f"{m.group(1)} [NAME]", text)
    text = LEAD_NAME.sub(lambda m: f"{m.group(1)} [NAME]", text)
    return _mask_seen_names(text)


def mask(*, data: Any, **kwargs) -> Any:
    """Langfuse mask hook: walk any span payload and mask every string in it."""
    if isinstance(data, str):
        return mask_text(data)
    if isinstance(data, dict):
        return {k: mask(data=v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask(data=v) for v in data]
    if hasattr(data, "content") and hasattr(data, "type"):  # LangChain messages
        return {"type": data.type, "content": mask(data=data.content)}
    if hasattr(data, "model_dump"):  # Pydantic models
        return mask(data=data.model_dump())
    return data


# Create the client once, with masking. get_client() and @observe reuse this instance.
langfuse = Langfuse(mask=mask)