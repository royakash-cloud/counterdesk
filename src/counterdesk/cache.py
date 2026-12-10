"""Milestone 10b: exact-match cache for model calls (rewrite, route, answer).

The key is the exact request sent to the model (model name + every message), plus the SOP file's
version. So a cached reply is reused only for an identical request: same question, same conversation
lines, same retrieved sections, same prompt. Change any of these, or edit the SOPs, and it misses.

- Stock levels are never cached: the stock tool still runs on every stock question.
- No semantic (similar-meaning) matching: "Can I give alprazolam..." and "Can I give clonazepam..."
  embed almost the same (scripts/cache_demo.py), so a near-match cache would serve the wrong answer.
- In memory, per process: LRU with a time limit. COUNTERDESK_CACHE=0 turns it off.
"""
import hashlib
import json
import os
import time
from collections import OrderedDict

from counterdesk.knowledge import load_sop

ENABLED = os.getenv("COUNTERDESK_CACHE", "1") != "0"
MAX_ITEMS = 512
TTL_SECONDS = 24 * 3600

_store: OrderedDict[str, tuple[float, object]] = OrderedDict()
_sop_version: str | None = None
stats = {"hits": 0, "misses": 0}


def sop_version() -> str:
    """Short hash of the SOP file: editing the SOPs invalidates every cached reply."""
    global _sop_version
    if _sop_version is None:
        _sop_version = hashlib.sha256(load_sop().encode("utf-8")).hexdigest()[:12]
    return _sop_version


def make_key(kind: str, model, messages: list[dict]) -> str:
    raw = json.dumps([kind, model, sop_version(), messages], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get(key: str):
    """The cached value, or None (also when the cache is off or the entry is too old)."""
    if not ENABLED:
        return None
    item = _store.get(key)
    if item is None or time.time() - item[0] > TTL_SECONDS:
        _store.pop(key, None)
        stats["misses"] += 1
        return None
    _store.move_to_end(key)  # most recently used
    stats["hits"] += 1
    return item[1]


def put(key: str, value) -> None:
    if not ENABLED:
        return
    _store[key] = (time.time(), value)
    _store.move_to_end(key)
    while len(_store) > MAX_ITEMS:
        _store.popitem(last=False)  # drop the least recently used


def clear() -> None:
    _store.clear()
    stats.update(hits=0, misses=0)