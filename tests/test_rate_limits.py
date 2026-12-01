"""
Rate limits on the free Groq tier: per-minute caps clear on their own, daily
caps do not, and a fallback model is only ever used with a label.
Offline: providers are stubbed.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import llm_factory  # noqa: E402
import rag  # noqa: E402

DAILY = (
    "Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` "
    "on tokens per day (TPD): Limit 200000, Used 199783, Requested 2152. "
    "Please try again in 13m55.92s.', 'code': 'rate_limit_exceeded'}}"
)
MINUTE = (
    "Error code: 429 - Rate limit reached on tokens per minute (TPM). Please try again in 21.9s."
)


@pytest.mark.parametrize(
    "text,seconds",
    [
        ("Please try again in 21.9s.", 21.9),
        ("Please try again in 13m55.92s.", 13 * 60 + 55.92),
        ("Please try again in 1h2m3s", 3723.0),
        ("Please try again in 4m", 240.0),
        ("no advice here", None),
    ],
)
def test_retry_after_parses_every_duration_format(text, seconds):
    got = rag.retry_after_seconds(Exception(text))
    assert got == pytest.approx(seconds) if seconds is not None else got is None


def test_daily_and_minute_limits_are_told_apart():
    assert rag.is_daily_limit(Exception(DAILY))
    assert not rag.is_daily_limit(Exception(MINUTE))


class _Failing:
    def __init__(self, message):
        self.message = message
        self.calls = 0

    def stream(self, prompt):
        self.calls += 1
        raise Exception(self.message)
        yield  # pragma: no cover - makes this a generator


def test_daily_limit_fails_fast_without_sleeping(monkeypatch):
    slept = []
    monkeypatch.setattr(rag.time, "sleep", lambda s: slept.append(s))
    llm = _Failing(DAILY)
    with pytest.raises(rag.RateLimited):
        list(rag.stream_answer(llm, "prompt"))
    assert llm.calls == 1 and slept == []


def test_a_wait_longer_than_max_wait_is_not_slept_through(monkeypatch):
    slept = []
    monkeypatch.setattr(rag.time, "sleep", lambda s: slept.append(s))
    llm = _Failing("429 rate limit. Please try again in 5m0s.")
    with pytest.raises(rag.RateLimited):
        list(rag.stream_answer(llm, "prompt", max_wait=65))
    assert slept == []


def test_minute_limit_still_retries_with_the_advised_wait(monkeypatch):
    slept = []
    monkeypatch.setattr(rag.time, "sleep", lambda s: slept.append(s))
    llm = _Failing(MINUTE)
    with pytest.raises(rag.RateLimited):
        list(rag.stream_answer(llm, "prompt", retries=2))
    assert slept == [pytest.approx(21.9), pytest.approx(21.9)]


def test_fallback_only_for_the_groq_primary_and_always_labelled(monkeypatch):
    monkeypatch.setattr(llm_factory, "_load_env", lambda: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    chain = llm_factory.fallback_choices(llm_factory.GROQ_CHOICE)
    assert chain and all(c.startswith("groq/") for c in chain)
    assert llm_factory.GROQ_CHOICE not in chain
    for c in chain:
        assert llm_factory.LABELS[c].startswith("Groq / ")
    assert llm_factory.fallback_choices(llm_factory.PHI3_CHOICE) == []


def test_no_fallback_without_a_key(monkeypatch):
    monkeypatch.setattr(llm_factory, "_load_env", lambda: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm_factory.fallback_choices(llm_factory.GROQ_CHOICE) == []


def test_unknown_groq_models_are_still_refused(monkeypatch):
    monkeypatch.setattr(llm_factory, "_load_env", lambda: None)
    with pytest.raises(ValueError):
        llm_factory.get_llm("groq/some-unlisted-model")
