"""Tests for llm.chat() with a fake API client (no network, no quota, no real cache or log)."""

import json
from types import SimpleNamespace

import pytest

import llm


class FakeClient:
    """Stands in for openai.OpenAI: returns the queued replies in order and counts requests."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.requests.append(params)
        content, finish_reason = self.replies.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=50),
            model="fake-model",
        )


@pytest.fixture
def fake_api(monkeypatch, tmp_path):
    """Use a temporary cache and log, no throttling, and a fake client with queued replies."""
    monkeypatch.setenv("BASE_URL", "http://fake")
    monkeypatch.setenv("MODEL_ID", "fake-model")
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "LOG_PATH", tmp_path / "calls.jsonl")
    monkeypatch.setattr(llm, "MIN_INTERVAL", 0.0)

    def install(*replies):
        client = FakeClient(replies)
        monkeypatch.setattr(llm, "_get_client", lambda: client)
        return client

    return install


def log_lines(tmp_path):
    return [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]


def test_finished_reply_is_returned_cached_and_logged(fake_api, tmp_path):
    client = fake_api(("Answer: 4", "stop"))

    first = llm.chat("2+2?", tag="t")
    second = llm.chat("2+2?", tag="t")

    assert len(client.requests) == 1                       # second call came from the cache
    assert (first.text, first.finish_reason, first.cached) == ("Answer: 4", "stop", False)
    assert (second.text, second.finish_reason, second.cached) == ("Answer: 4", "stop", True)
    assert second.completion_tokens == 50                  # cached calls keep their token counts
    assert [line["finish_reason"] for line in log_lines(tmp_path)] == ["stop", "stop"]


def test_cut_off_reply_is_flagged(fake_api, tmp_path):
    fake_api(("Let me think about this for a long", "length"))

    result = llm.chat("hard question", max_tokens=8)

    assert result.finish_reason == "length"
    assert log_lines(tmp_path)[0]["finish_reason"] == "length"


def test_empty_cut_off_reply_is_cached(fake_api):
    # The whole budget went to hidden reasoning: retrying would only spend it again.
    client = fake_api(("", "length"))

    first = llm.chat("hard question", max_tokens=8)
    second = llm.chat("hard question", max_tokens=8)

    assert len(client.requests) == 1
    assert first.text == second.text == ""
    assert second.cached and second.finish_reason == "length"


def test_other_empty_reply_is_retried_next_run(fake_api):
    # An empty reply that was not cut off is probably a provider glitch: do not cache it.
    client = fake_api(("", "stop"), ("Answer: 4", "stop"))

    first = llm.chat("2+2?")
    second = llm.chat("2+2?")

    assert len(client.requests) == 2
    assert first.text == "" and not first.cached
    assert second.text == "Answer: 4"


def test_old_cache_entries_without_finish_reason_still_work(fake_api):
    client = fake_api(("Answer: 4", "stop"))
    llm.chat("2+2?")

    # Remove the field, as in entries cached before it was recorded.
    entry_path = next(llm.CACHE_DIR.glob("*.json"))
    entry = json.loads(entry_path.read_text())
    del entry["finish_reason"]
    entry_path.write_text(json.dumps(entry))

    result = llm.chat("2+2?")
    assert result.cached and result.finish_reason is None
    assert len(client.requests) == 1


def test_sample_id_gives_independent_cached_samples(fake_api):
    client = fake_api(("Answer: 4", "stop"), ("Answer: 5", "stop"))

    a = llm.chat("2+2?", sample_id=0, temperature=0.7)
    b = llm.chat("2+2?", sample_id=1, temperature=0.7)

    assert len(client.requests) == 2
    assert (a.text, b.text) == ("Answer: 4", "Answer: 5")


def test_request_timeout_default_and_override(monkeypatch):
    monkeypatch.delenv("REQUEST_TIMEOUT", raising=False)
    assert llm._request_timeout() == 120.0
    monkeypatch.setenv("REQUEST_TIMEOUT", "")            # empty line in .env: default
    assert llm._request_timeout() == 120.0
    monkeypatch.setenv("REQUEST_TIMEOUT", "600")
    assert llm._request_timeout() == 600.0
    for bad in ("ten", "0", "-5"):
        monkeypatch.setenv("REQUEST_TIMEOUT", bad)
        with pytest.raises(RuntimeError):
            llm._request_timeout()


def test_client_uses_the_timeout(monkeypatch):
    created = {}
    monkeypatch.setattr(llm.openai, "OpenAI", lambda **kwargs: created.update(kwargs) or "client")
    monkeypatch.setattr(llm, "_client", None)
    monkeypatch.setenv("BASE_URL", "http://fake")
    monkeypatch.setenv("API_KEY", "key")
    monkeypatch.setenv("REQUEST_TIMEOUT", "600")

    assert llm._get_client() == "client"
    assert created["timeout"] == 600.0 and created["max_retries"] == 0
    monkeypatch.setattr(llm, "_client", None)            # do not leak the fake client into other tests

def test_request_rate_default_and_override(monkeypatch):
    monkeypatch.delenv(
        "REQUESTS_PER_MINUTE", raising=False
    )

    assert llm._requests_per_minute() == 37

    monkeypatch.setenv("REQUESTS_PER_MINUTE", "")
    assert llm._requests_per_minute() == 37

    monkeypatch.setenv("REQUESTS_PER_MINUTE", "20")
    assert llm._requests_per_minute() == 20

    monkeypatch.setenv("REQUESTS_PER_MINUTE", "60")
    assert llm._requests_per_minute() == 60


def test_invalid_request_rate(monkeypatch):
    for bad in ("0", "-10", "abc", "2.5"):
        monkeypatch.setenv("REQUESTS_PER_MINUTE", bad)

        with pytest.raises(RuntimeError):
            llm._requests_per_minute()