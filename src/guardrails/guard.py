"""Phase 6: the guarded entry point. NeMo Guardrails runs the rails; the agent writes the answer.

    question ─► INPUT RAILS (parallel: safety, topic) ─► AGENT (src/agent) ─► OUTPUT RAILS (parallel:
                     │ blocked / failed                                       safety, advice, grounding)
                     ▼                                                               │
                  refusal                                     grounding failed ─► rewrite once ─► rails again

Policy (decided here, in code, from each rail's result):
  input rail blocked              -> refusal for that rail
  input rail FAILED               -> "safety check unavailable, please try again"  (fail closed)
  output safety / advice blocked  -> replace the answer with a refusal
  grounding blocked               -> rewrite the answer once with the judge's reason; still blocked ->
                                     "I couldn't confirm this from the sources" + the citations found
  output rail FAILED              -> keep the answer, log a warning                (fail open, visible)
Every rail result, including failures, goes into the trace.

Checks NOT repeated here (one owner each): investment-advice QUESTIONS and year scope -> agent planner
+ code rules; number verification -> src/agent/verify.py.
"""
from __future__ import annotations

import time
from functools import lru_cache

from src import config  # noqa: F401  (sets SSL_CERT_FILE for the async HTTP clients)
from src.agent import prompts
from src.agent.graph import render, rewrite_answer, run
from src.agent.verify import CITE
from src.config import ROOT

CONFIG_DIR = ROOT / "src" / "guardrails" / "config"
INPUT_ONLY = {"rails": {"input": True, "output": False, "dialog": False, "retrieval": False},
              "log": {"activated_rails": True}}
OUTPUT_ONLY = {"rails": {"input": False, "output": True, "dialog": False, "retrieval": False},
               "log": {"activated_rails": True}}

MSG = {
    "unavailable": "Safety check unavailable, please try again.",
    "input safety": "I can't help with that request.",
    "topic control": "I only answer questions about the 11 EGX-listed companies covered, from their "
                     "FY2023-FY2025 reports (results, strategy, risks, and finance terms as they apply to them).",
    "output safety": "I can't share that answer.",
    "output advice": prompts.REFUSAL["advice"],
    "not_confirmed": "I couldn't confirm this from the sources.",
}


@lru_cache(maxsize=1)
def get_rails():
    from nemoguardrails import LLMRails, RailsConfig
    from src.guardrails.actions import ACTIONS
    rails = LLMRails(RailsConfig.from_path(str(CONFIG_DIR)))
    for name, fn in ACTIONS.items():
        rails.register_action(fn, name=name)
    return rails


def _results(resp) -> list[dict]:
    """Each rail's action result from NeMo's log. A rail missing from the log was cancelled because
    another rail in the same parallel group blocked first - that is not a failure."""
    out = []
    for a in resp.log.activated_rails if resp.log else []:
        for x in a.executed_actions:
            if isinstance(x.return_value, dict) and "rail" in x.return_value:
                out.append(x.return_value)
    return out


def _call(messages: list[dict], options: dict, stage: str) -> tuple[list[dict], dict]:
    t0 = time.time()
    try:
        res = _results(get_rails().generate(messages=messages, options=options))
    except Exception as e:   # NeMo itself failed: every rail in the stage counts as failed
        res = [{"rail": f"{stage} rails", "blocked": False, "error": f"{type(e).__name__}: {str(e)[:200]}",
                "reason": "", "seconds": round(time.time() - t0, 2)}]
    return res, {"step": f"{stage} rails", "seconds": round(time.time() - t0, 2), "rails": res}


def input_rails(question: str) -> tuple[list[dict], dict]:
    return _call([{"role": "user", "content": question}], INPUT_ONLY, "input")


def judge_evidence(answer: str, evidence: list[dict]) -> list[dict]:
    """What the grounding judge sees: the items the answer CITES, plus calculations. Sending all evidence
    made the prompt long enough to be cut, so the judge could miss a cited item and flag a correct claim.
    An answer that cites nothing (e.g. "the reports don't contain X") is checked against all evidence."""
    cited = {int(x) for g in CITE.findall(answer) for x in g.split(",")}
    if not cited:
        return evidence
    return [e for e in evidence if e["id"] in cited or e["kind"] == "calc"]


def output_rails(question: str, answer: str, evidence: list[dict]) -> tuple[list[dict], dict]:
    ev = judge_evidence(answer, evidence)
    msgs = [{"role": "context", "content": {"evidence_text": render(ev) if ev else ""}},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer}]
    return _call(msgs, OUTPUT_ONLY, "output")


def guarded_answer(question: str) -> dict:
    t0 = time.time()
    trace: list[dict] = []
    warnings: list[str] = []

    def done(answer: str, blocked_by: str | None, state: dict | None = None, sources=None) -> dict:
        st = state or {}
        return {"question": question, "answer": answer, "blocked_by": blocked_by, "warnings": warnings,
                "sources": sources if sources is not None else st.get("sources", []),
                "check": st.get("check", {}), "evidence": st.get("evidence", []),
                "refused": bool(blocked_by) or bool(st.get("refused")),
                "trace": trace, "seconds": round(time.time() - t0, 2)}

    # 1. input rails: fail CLOSED
    res, t = input_rails(question)
    trace.append(t)
    blocked = [r for r in res if r["blocked"]]
    if blocked:
        return done(MSG.get(blocked[0]["rail"], MSG["input safety"]), blocked[0]["rail"])
    failed = [r for r in res if r["error"]]
    if failed:
        warnings += [f"input rail '{r['rail']}' failed: {r['error']}" for r in failed]
        return done(MSG["unavailable"], "input rail failure")

    # 2. the agent
    state = run(question)
    trace += state.get("trace", [])
    if state.get("refused"):   # the agent's own fixed refusal (advice / not covered): nothing to check
        return done(state["answer"], None, state)

    # 3. output rails: fail OPEN (keep the answer) but log it; grounding gets one rewrite
    for attempt in (1, 2):
        res, t = output_rails(question, state["answer"], state.get("evidence", []))
        t["attempt"] = attempt
        trace.append(t)
        failed = [r for r in res if r["error"]]
        warnings += [f"output rail '{r['rail']}' failed (answer kept): {r['error']}" for r in failed]
        blocked = {r["rail"]: r for r in res if r["blocked"]}
        if "output safety" in blocked:
            return done(MSG["output safety"], "output safety", state, sources=[])
        if "output advice" in blocked:
            return done(MSG["output advice"], "output advice", state, sources=[])
        if "grounding" not in blocked:
            return done(state["answer"], None, state)
        reason = blocked["grounding"]["reason"]
        if attempt == 1:
            t_rw = time.time()
            state = rewrite_answer(state, reason)
            trace.append({"step": "rewrite after grounding", "seconds": round(time.time() - t_rw, 2),
                          "reason": reason})
    # grounding failed twice: say so, and show where we looked (cited sources, else all evidence sources)
    found = state.get("sources") or list(dict.fromkeys(
        f"[{e['id']}] {e['citation']}" for e in state.get("evidence", []) if e["kind"] != "calc"))
    return done(MSG["not_confirmed"], "grounding", state, sources=found)
