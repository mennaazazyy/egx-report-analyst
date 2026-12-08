"""HTTP 429 retry: the agent LLM and the guard rails retry a rate-limit error, and nothing else."""
import asyncio
from types import SimpleNamespace

import pytest

from src.agent import graph
from src.guardrails import actions
from src.retrieval import embed as emb


class Flaky:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0

    def _next(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(content='{"ok": true}')

    def invoke(self, prompt):
        return self._next()

    async def ainvoke(self, prompt):
        return self._next()


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(emb, "RATE_LIMIT_BACKOFF", (0, 0, 0))
    monkeypatch.setattr(emb._limiter, "wait", lambda: None)


def test_llm_retries_429(monkeypatch):
    f = Flaky([Exception("[429] Too Many Requests")] * 2)
    monkeypatch.setattr(graph, "_llm", lambda max_tokens=1500: f)
    assert graph.llm("hi") == '{"ok": true}' and f.calls == 3


def test_llm_does_not_retry_other_errors(monkeypatch):
    f = Flaky([Exception("[400] Bad Request")])
    monkeypatch.setattr(graph, "_llm", lambda max_tokens=1500: f)
    with pytest.raises(Exception, match="400"):
        graph.llm("hi")
    assert f.calls == 1


def test_llm_gives_up_after_three_retries(monkeypatch):
    f = Flaky([Exception("[429] Too Many Requests")] * 4)
    monkeypatch.setattr(graph, "_llm", lambda max_tokens=1500: f)
    with pytest.raises(Exception, match="429"):
        graph.llm("hi")
    assert f.calls == 4


def test_rail_retries_429(monkeypatch):
    f = Flaky([Exception("[429] Too Many Requests")])
    monkeypatch.setattr(actions, "_chat", lambda *a, **k: f)
    assert asyncio.run(actions._ask_json("m", "p", timeout=5)) == {"ok": True} and f.calls == 2
