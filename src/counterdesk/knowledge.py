"""Load and split CounterDesk SOP files."""
import re
from pathlib import Path

# knowledge.py -> counterdesk -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOP_PATH = PROJECT_ROOT / "data" / "sops" / "counterdesk_sops_v2.txt"

SOP_RE = re.compile(r"^(SOP-\d+):\s*(.+)$")        # SOP-05: Expiry management — draft
STATUS_RE = re.compile(r"^Status:\s*(.+)$")        # Status: Draft for CounterDesk...
SECTION_RE = re.compile(r"^§(\d+)\s*—\s*(.+)$")    # §3 — Removal from sale


def load_sop(path: Path = SOP_PATH) -> str:
    """Return the full text of an SOP file."""
    return Path(path).read_text(encoding="utf-8")


def split_sop(text: str) -> list[dict]:
    """Split SOP text into one chunk per § section."""
    chunks: list[dict] = []
    current: dict | None = None
    sop_id = sop_title = sop_status = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        if m := SOP_RE.match(line):
            # New SOP: close the last section of the previous SOP.
            if current:
                chunks.append(current)
            current = None
            sop_id, sop_title, sop_status = m.group(1), m.group(2), ""

        elif (m := STATUS_RE.match(line)) and sop_id and current is None:
            # Status line sits between the SOP heading and its §1.
            sop_status = m.group(1)

        elif m := SECTION_RE.match(line):
            if current:
                chunks.append(current)
            section = f"§{m.group(1)}"
            current = {
                "id": f"{sop_id} {section}",
                "sop_id": sop_id,
                "sop_title": sop_title,
                "sop_status": sop_status,
                "section": section,
                "title": m.group(2),
                "lines": [],
            }

        elif current:
            current["lines"].append(line)
        # Anything else (Topics list) is outside any section and is skipped.

    if current:
        chunks.append(current)

    for c in chunks:
        c["text"] = "\n".join(c.pop("lines"))
    return chunks


def prepare_embedding_texts(chunks: list[dict]) -> list[str]:
    """Text to embed: SOP and section titles first, then the rule itself."""
    return [
        f"{c['sop_id']} {c['sop_title']} | {c['section']} {c['title']}\n{c['text']}"
        for c in chunks
    ]