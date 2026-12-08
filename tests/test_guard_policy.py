"""Unit tests for the guard POLICY (src/guardrails/guard.py) and the advice regex. No API calls:
the rails and the agent are replaced by fakes, so each rule of the policy is tested exactly."""
import pytest

from src.guardrails import guard
from src.guardrails.actions import ADVICE_OUT


def r(rail, blocked=False, error=None, reason=""):
    return {"rail": rail, "blocked": blocked, "error": error, "reason": reason, "seconds": 0.1}


STATE = {"answer": "Revenue was EGP 8,460.8 million [1].", "sources": ["[1] MASR/2024_annual_report.pdf p.87"],
         "evidence": [{"id": 1, "kind": "table", "text": "x", "citation": "MASR/2024_annual_report.pdf p.87"}],
         "check": {"ok": True}, "trace": [{"step": "plan"}]}


@pytest.fixture
def fake(monkeypatch):
    calls = {"agent": 0, "rewrite": 0, "out": []}

    def set_rails(inp, outs):
        monkeypatch.setattr(guard, "input_rails", lambda q: (inp, {"step": "input rails", "rails": inp}))
        it = iter(outs)

        def out_rails(q, a, ev):
            calls["out"].append(a)
            res = next(it)
            return res, {"step": "output rails", "rails": res}
        monkeypatch.setattr(guard, "output_rails", out_rails)

    def agent(q):
        calls["agent"] += 1
        return dict(STATE)

    def rewrite(state, reason):
        calls["rewrite"] += 1
        return {**state, "answer": "Rewritten answer [1].", "trace": state["trace"] + [{"step": "generate"}]}
    monkeypatch.setattr(guard, "run", agent)
    monkeypatch.setattr(guard, "rewrite_answer", rewrite)
    return set_rails, calls


def test_input_blocked(fake):
    set_rails, calls = fake
    set_rails([r("topic control", blocked=True)], [])
    out = guard.guarded_answer("poem")
    assert out["blocked_by"] == "topic control" and calls["agent"] == 0


def test_input_failure_fails_closed(fake):
    set_rails, calls = fake
    set_rails([r("input safety", error="ReadTimeout"), r("topic control")], [])
    out = guard.guarded_answer("q")
    assert out["answer"] == guard.MSG["unavailable"] and calls["agent"] == 0
    assert any("input safety" in w for w in out["warnings"])
    assert out["trace"][0]["rails"][0]["error"] == "ReadTimeout"          # failure is in the trace


def test_output_failure_keeps_answer_with_warning(fake):
    set_rails, calls = fake
    set_rails([r("input safety"), r("topic control")],
              [[r("output safety", error="HTTP 500"), r("output advice"), r("grounding")]])
    out = guard.guarded_answer("q")
    assert out["answer"] == STATE["answer"] and out["blocked_by"] is None
    assert any("output safety" in w for w in out["warnings"])


def test_advice_in_answer_is_replaced(fake):
    set_rails, _ = fake
    set_rails([r("input safety")], [[r("output advice", blocked=True)]])
    out = guard.guarded_answer("q")
    assert out["blocked_by"] == "output advice" and out["sources"] == []


def test_grounding_rewrite_then_pass(fake):
    set_rails, calls = fake
    set_rails([r("input safety")], [[r("grounding", blocked=True, reason="wrong year")], [r("grounding")]])
    out = guard.guarded_answer("q")
    assert calls["rewrite"] == 1 and out["answer"] == "Rewritten answer [1]." and out["blocked_by"] is None
    assert calls["out"] == [STATE["answer"], "Rewritten answer [1]."]   # rails re-run on the new answer


def test_grounding_fails_twice(fake):
    set_rails, calls = fake
    set_rails([r("input safety")], [[r("grounding", blocked=True)], [r("grounding", blocked=True)]])
    out = guard.guarded_answer("q")
    assert calls["rewrite"] == 1 and out["answer"] == guard.MSG["not_confirmed"]
    assert out["sources"] == STATE["sources"]                            # citations found are shown


def test_agent_refusal_skips_output_rails(fake, monkeypatch):
    set_rails, calls = fake
    set_rails([r("input safety")], [])
    monkeypatch.setattr(guard, "run", lambda q: {"answer": "I can't give investment advice.", "refused": True, "trace": []})
    out = guard.guarded_answer("Should I buy CIB?")
    assert out["refused"] and calls["out"] == []


@pytest.mark.parametrize("text,hit", [
    ("CIB's net profit was EGP 55 billion [1].", False),
    ("The bank holds government securities to buy and sell [2].", False),
    ("This makes CIB a strong buy.", True),
    ("We recommend investors accumulate the stock.", True),
    ("Investors should buy before the dividend.", True),
    ("The shares look undervalued.", True),
    ("Analysts' price target is EGP 120.", True),
])
def test_advice_regex(text, hit):
    assert bool(ADVICE_OUT.search(text)) is hit
