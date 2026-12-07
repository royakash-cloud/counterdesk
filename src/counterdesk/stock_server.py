"""Milestone 5: MCP server for the fictional sample stock list.

Tool:     check_stock(name)  - batches, quantities and sale status, with SOP-05 §3 applied here
Resource: sop://{sop_id}     - the full text of one SOP, e.g. sop://SOP-05

The expiry rule lives in the server, so no client can skip it.
Run as a stdio server:  uv run python -m counterdesk.stock_server
"""
import csv
import difflib
import os
import re
from datetime import date

from fastmcp import FastMCP
from fastmcp.exceptions import ResourceError

from counterdesk.knowledge import PROJECT_ROOT, load_sop, split_sop

STOCK_CSV = PROJECT_ROOT / "data" / "sample_stock.csv"
REMOVAL_MONTHS = 3  # SOP-05 §3: remove from sale three months before expiry

mcp = FastMCP("counterdesk-stock", instructions="Fictional sample stock for the CounterDesk demo. Not real inventory.")


def current_date() -> date:
    """Today's date; COUNTERDESK_TODAY=YYYY-MM-DD overrides it for repeatable tests."""
    override = os.getenv("COUNTERDESK_TODAY")
    return date.fromisoformat(override) if override else date.today()


def normalise(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"(\d)\s*(mg|mcg|ml|iu)\b", r"\1 \2", text)  # "0.5mg" -> "0.5 mg"
    return re.sub(r"\s+", " ", text)


def word_matches(word: str, name_words: list[str]) -> bool:
    """Whole-word match, allowing a plural: "tablets" matches "tablet", but "5" doesn't match "0.25"."""
    return any(t == word or t == word.rstrip("s") for t in name_words)


def load_stock() -> list[dict]:
    with open(STOCK_CSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["qty"] = int(r["qty"])
        r["fridge"] = r["fridge"].strip().lower() == "yes"
    return rows


def months_left(expiry: str, today: date) -> int:
    """Whole months from this month to the expiry month (expiry is YYYY-MM, valid to month end)."""
    year, month = map(int, expiry.split("-"))
    return (year * 12 + month) - (today.year * 12 + today.month)


def batch_status(row: dict, today: date) -> str:
    left = months_left(row["expiry"], today)
    if left < 0:
        return "expired: move to the expired-items shelf (SOP-05 §4)"
    if left <= REMOVAL_MONTHS:
        return "not for sale: within 3 months of expiry (SOP-05 §3)"
    if row["qty"] == 0:
        return "out of stock"
    return "available"


def product_notes(name: str, category: str, fridge: bool) -> list[str]:
    notes = []
    if category == "H1":
        notes.append("Schedule H1: record in the H1 register at dispensing (SOP-02 §4)")
    if category in ("H1", "Rx"):
        notes.append("Prescription required (SOP-02 §2)")
    if "alprazolam" in name.lower():
        notes.append("Every alprazolam supply needs senior pharmacist approval (SOP-02 §3)")
    if fridge:
        notes.append("Refrigerated: keep at 2-8°C (SOP-04 §1)")
    return notes


def stock_report(name: str, today: date | None = None) -> dict:
    """Plain-Python version of the tool, so it can be tested without MCP."""
    today = today or current_date()
    rows = load_stock()
    words = normalise(name).split()
    matches = [r for r in rows
               if words and all(word_matches(w, normalise(r["name"]).split()) for w in words)]

    products: dict[str, dict] = {}
    for r in matches:
        p = products.setdefault(r["name"], {
            "name": r["name"], "category": r["category"], "fridge": r["fridge"],
            "sellable_qty": 0, "batches": [],
            "notes": product_notes(r["name"], r["category"], r["fridge"]),
        })
        status = batch_status(r, today)
        p["batches"].append({"batch": r["batch"], "expiry": r["expiry"], "qty": r["qty"], "status": status})
        if status == "available":
            p["sellable_qty"] += r["qty"]

    suggestions = []
    if not matches:  # typo help: compare each query word with the generic names
        generics = sorted({normalise(r["name"]).split()[0] for r in rows})
        close = {g for w in words for g in difflib.get_close_matches(w, generics, n=2, cutoff=0.75)}
        suggestions = sorted({r["name"] for r in rows if normalise(r["name"]).split()[0] in close})

    return {
        "query": name,
        "found": bool(matches),
        "products": list(products.values()),
        "suggestions": suggestions,
        "rule": "SOP-05 §3: stock within 3 months of expiry is removed from sale.",
        "checked_on": today.isoformat(),
        "data": "fictional sample stock",
    }


def sop_text(sop_id: str) -> str:
    chunks = [c for c in split_sop(load_sop()) if c["sop_id"] == sop_id.upper()]
    if not chunks:
        raise ResourceError(f"Unknown SOP id: {sop_id}")  # sent to the client as a clean error
    head = f"{chunks[0]['sop_id']}: {chunks[0]['sop_title']}"
    body = "\n".join(f"{c['id'].split()[-1]} {c['title']}\n{c['text']}" for c in chunks)  # "§3 Title"
    return f"{head}\n{body}"


@mcp.tool
def check_stock(name: str) -> dict:
    """Look up a medicine in the sample stock list. Returns each batch with expiry, quantity and
    sale status (expiry rule SOP-05 §3 applied), the sellable quantity, and SOP notes."""
    return stock_report(name)


@mcp.resource("sop://{sop_id}")
def get_sop(sop_id: str) -> str:
    """Full text of one SOP, e.g. sop://SOP-05."""
    return sop_text(sop_id)


if __name__ == "__main__":
    mcp.run()  # stdio transport