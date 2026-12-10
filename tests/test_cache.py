"""Milestone 10b: exact-match cache (no API calls; the Groq client is faked)."""
import json
from types import SimpleNamespace as NS

import pytest

from counterdesk import answer, cache


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(cache, "ENABLED", True)
    cache.clear()
    yield
    cache.clear()


def ask_messages(medicine: str) -> list[dict]:
    return [{"role": "user", "content": f"Can I give {medicine} without the senior pharmacist?"}]


def test_similar_questions_get_different_keys():
    # the semantic-cache trap: near-identical wording, different medicine, different SOP answer
    assert cache.make_key("answer", "m", ask_messages("alprazolam")) != cache.make_key("answer", "m", ask_messages("clonazepam"))


def test_hit_after_put_and_off_switch(monkeypatch):
    key = cache.make_key("answer", "m", ask_messages("alprazolam"))
    assert cache.get(key) is None
    cache.put(key, "reply")
    assert cache.get(key) == "reply"
    monkeypatch.setattr(cache, "ENABLED", False)
    assert cache.get(key) is None


def test_old_entries_expire(monkeypatch):
    key = cache.make_key("answer", "m", ask_messages("alprazolam"))
    cache.put(key, "reply")
    monkeypatch.setattr(cache, "TTL_SECONDS", -1)
    assert cache.get(key) is None


def test_least_recently_used_is_dropped(monkeypatch):
    monkeypatch.setattr(cache, "MAX_ITEMS", 2)
    keys = [cache.make_key("answer", "m", ask_messages(m)) for m in ("a", "b", "c")]
    cache.put(keys[0], 0)
    cache.put(keys[1], 1)
    cache.get(keys[0])      # a is now the most recently used
    cache.put(keys[2], 2)   # so b is dropped
    assert cache.get(keys[1]) is None and cache.get(keys[0]) == 0 and cache.get(keys[2]) == 2


class FakeClient:
    """Counts calls; answers with the given texts in order."""
    def __init__(self, texts):
        self.texts, self.calls = list(texts), 0
        self.chat = NS(completions=self)

    def create(self, **kw):
        self.calls += 1
        content = json.dumps({"answer": self.texts.pop(0), "citations": ["SOP-02 §3"], "needs_pharmacist": True})
        return NS(choices=[NS(message=NS(content=content))],
                  usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=15))


def test_call_structured_reuses_only_identical_requests(monkeypatch):
    fake = FakeClient(["No, senior approval is needed.", "Refer it to the senior pharmacist."])
    monkeypatch.setattr(answer, "_client", fake)
    first, attempts = answer.call_structured(ask_messages("alprazolam"), answer.Answer, "answer")
    again, cached_attempts = answer.call_structured(ask_messages("alprazolam"), answer.Answer, "answer")
    assert fake.calls == 1 and again is first and cached_attempts == 0
    answer.call_structured(ask_messages("clonazepam"), answer.Answer, "answer")
    assert fake.calls == 2


def test_replies_that_fail_a_check_are_not_cached(monkeypatch):
    # a cut-off reply fails check_answer, the retry passes: only the good reply is stored
    fake = FakeClient(["Refer it to the", "Refer it to the senior pharmacist."])
    monkeypatch.setattr(answer, "_client", fake)
    response, attempts = answer.call_structured(ask_messages("alprazolam"), answer.Answer, "answer",
                                                check=answer.check_answer)
    assert attempts == 2
    again, cached_attempts = answer.call_structured(ask_messages("alprazolam"), answer.Answer, "answer",
                                                    check=answer.check_answer)
    assert cached_attempts == 0 and again is response