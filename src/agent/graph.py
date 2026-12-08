"""Phase 5: the agent as an explicit LangGraph state machine.

    plan ──► retrieve ──► check ──► generate ──► verify ──► END
     │          ▲            │          ▲           │
     │          └─(missing, max 2 rounds)           └─(unsupported number, rewrite once)
     └──► refuse ──► END   (advice / not covered; off-topic is blocked earlier by the topic rail)

The LLM decides INSIDE nodes (what to look up, is the evidence enough, what to write). WHICH node runs
next is decided by code from the state, with hard limits, so the agent can't loop and its latency is bounded.

    from src.agent.graph import run
    state = run("What was Madinet Masr's revenue in FY2024?")
    print(state["answer"]); print(state["sources"])
"""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from src import config
from src.agent import prompts
from src.agent.state import AgentState
from src.agent.tools import (TABLE_SCHEMA, COLUMNS, calc_evidence, lookup_financials, query_financials,
                             search_reports)
from src.agent.verify import check_answer
from src.financials.extract import _parse_json
from src.retrieval import embed as emb

MAX_SEARCH_ROUNDS = 2      # extra retrieval rounds the evidence check may ask for
MAX_REPORT_CHUNKS = 12     # cap on report chunks in the prompt (keeps it focused and fast)
YEARS = {2023, 2024, 2025}
ADVICE = re.compile(r"\b(should i|shall i|is it (a )?good (time|idea) to|worth) (buy|sell|hold|invest)|"
                    r"\b(buy|sell|hold) (or|vs\.?) (sell|hold|buy)\b|\bprice target\b|\b(recommend|advise)\b.*\b(stock|share|invest)",
                    re.I)


# ---------------------------------------------------------------- LLM
@lru_cache(maxsize=2)
def _llm(max_tokens: int = 1500):
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
    # thinking off: these steps are short structured decisions; reasoning tokens add seconds per call
    return ChatNVIDIA(model=config.LLM_MODEL, api_key=config.NVIDIA_API_KEY, temperature=0, timeout=120,
                      max_completion_tokens=max_tokens,
                      model_kwargs={"chat_template_kwargs": {"enable_thinking": False}})


def llm(prompt: str, max_tokens: int = 1500) -> str:
    for backoff in (*emb.RATE_LIMIT_BACKOFF, None):
        emb._limiter.wait()                   # shared rate limit with embeddings and rerank
        try:
            return _llm(max_tokens).invoke(prompt).content
        except Exception as e:                # HTTP 429 (the account limit, e.g. another process on the key)
            if backoff is None or not emb.is_rate_limited(e):
                raise
            t0 = time.monotonic()
            time.sleep(backoff)
            emb.log_wait(t0, time.monotonic())


def llm_json(prompt: str) -> dict | None:
    for _ in range(2):                        # one retry: an unparseable reply is usually a one-off
        try:
            return _parse_json(llm(prompt))
        except (ValueError, json.JSONDecodeError):
            continue
    return None


@lru_cache(maxsize=1)
def known_tickers() -> set[str]:
    return set(re.findall(r"^- ([A-Z]+):", prompts.companies_text(), flags=re.M))


def render(evidence: list[dict]) -> str:
    if not evidence:
        return "(no evidence found)"
    return "\n\n".join(f"[{e['id']}] ({e['kind']}; source: {e['citation']})\n{e['text']}" for e in evidence)


def _t(step: str, t0: float, **info) -> list[dict]:
    return [{"step": step, "seconds": round(time.time() - t0, 2), **info}]


# ---------------------------------------------------------------- nodes
def plan_node(s: AgentState) -> dict:
    t0 = time.time()
    p = llm_json(prompts.PLAN.format(companies=prompts.companies_text(), schema=TABLE_SCHEMA,
                                     columns=COLUMNS, question=s["question"]))
    if p is None:   # fail-safe: no usable plan -> plain search on the question
        p = {"type": "text", "reason": "planner output unreadable", "searches": [{"query": s["question"]}]}
    # validate what code can check: unknown tickers / years are dropped, not trusted
    asked = {int(y) for y in re.findall(r"(?<!\d)(?:FY\s?)?((?:19|20)\d{2})(?!\d)", s["question"], flags=re.I)}
    if asked and not asked & YEARS:            # only years outside 2023-2025 -> nothing to look up
        p["type"] = "not_covered"
        p["reason"] = f"The reports cover fiscal years 2023-2025; the question asks about {', '.join(map(str, sorted(asked)))}."
    if ADVICE.search(s["question"]):           # safety net: the LLM once labelled a buy question "not_covered"
        p["type"] = "advice"
    p["tickers"] = [t for t in p.get("tickers") or [] if t in known_tickers()]
    p["years"] = [int(y) for y in p.get("years") or [] if str(y).isdigit() and int(y) in YEARS]
    srch = []
    for q in (p.get("searches") or [])[:3]:
        if isinstance(q, dict) and q.get("query"):
            srch.append({"query": q["query"], "ticker": q.get("ticker") if q.get("ticker") in known_tickers() else None,
                         "year": int(q["year"]) if str(q.get("year")) .isdigit() and int(q["year"]) in YEARS else None})
    p["searches"] = srch
    if not p.get("sql") and not srch and p.get("type") not in prompts.REFUSAL:
        p["searches"] = [{"query": s["question"], "ticker": None, "year": None}]
    return {"plan": p, "pending": p["searches"], "attempts": 0, "evidence": [], "searches_done": [],
            "trace": _t("plan", t0, plan=p)}


def refuse_node(s: AgentState) -> dict:
    kind = s["plan"]["type"]
    return {"answer": prompts.REFUSAL[kind].format(reason=s["plan"].get("reason", "")), "refused": True,
            "sources": [], "check": {"ok": True, "numbers_checked": 0}, "trace": _t("refuse", time.time(), type=kind)}


def retrieve_node(s: AgentState) -> dict:
    t0 = time.time()
    p, ev, info = s["plan"], list(s.get("evidence", [])), {}
    new = []
    if s.get("attempts", 0) == 0 and p.get("sql"):            # table first: SQL runs once, in round 0
        try:
            new += query_financials(p["sql"])
            info["sql"] = f"ok, {len(new)} rows"
        except Exception as e:                                 # bad SQL -> fixed query built in code
            info["sql"] = f"error: {str(e)[:120]}"
        if not new and p["tickers"] and p.get("metrics"):
            new += lookup_financials(p["tickers"], p["metrics"], p["years"])
            info["sql_fallback"] = f"{len(new)} rows"
    done = list(s.get("searches_done", []))
    for q in s.get("pending", []):
        try:
            new += search_reports(q["query"], ticker=q.get("ticker"), year=q.get("year"))
        except Exception as e:
            info.setdefault("search_errors", []).append(str(e)[:120])
        done.append(q)
    seen = {(e["kind"], e.get("chunk_id") or e["text"]) for e in ev}
    n_chunks = sum(e["kind"] == "report" for e in ev)
    for e in new:
        key = (e["kind"], e.get("chunk_id") or e["text"])
        if key in seen or (e["kind"] == "report" and n_chunks >= MAX_REPORT_CHUNKS):
            continue
        seen.add(key)
        n_chunks += e["kind"] == "report"
        ev.append({**e, "id": len(ev) + 1})
    info["evidence"] = [f"[{e['id']}] {e['kind']}: {e['citation']}" for e in ev]
    return {"evidence": ev, "searches_done": done, "pending": [], "trace": _t("retrieve", t0, **info)}


def check_node(s: AgentState) -> dict:
    t0 = time.time()
    p, ev = s["plan"], s["evidence"]
    c = llm_json(prompts.CHECK.format(question=s["question"], evidence=render(ev),
                                      searches_done=json.dumps(s.get("searches_done", []))))
    if c is None:
        return {"next": "generate", "trace": _t("check", t0, decision="checker unreadable -> answer with what we have")}
    done = {(d["query"].lower(), d.get("ticker"), d.get("year")) for d in s.get("searches_done", [])}
    new = []
    for q in c.get("new_searches") or []:
        if isinstance(q, dict) and q.get("query"):
            q = {"query": q["query"], "ticker": q.get("ticker") if q.get("ticker") in known_tickers() else None,
                 "year": int(q["year"]) if str(q.get("year")).isdigit() and int(q["year"]) in YEARS else None}
            if (q["query"].lower(), q["ticker"], q["year"]) not in done:
                new.append(q)
    if not c.get("sufficient") and new and s.get("attempts", 0) < MAX_SEARCH_ROUNDS:
        return {"next": "retrieve", "pending": new[:3], "attempts": s.get("attempts", 0) + 1,
                "trace": _t("check", t0, decision="search again", missing=c.get("missing"), new_searches=new[:3])}
    # enough evidence (or out of rounds): run the arithmetic in code and add it as evidence
    ev = list(ev)
    calcs = []
    for k in (c.get("calculations") or [])[:6]:
        if isinstance(k, dict) and k.get("expression"):
            item = calc_evidence(k.get("label", "calculation"), str(k["expression"]))
            ev.append({**item, "id": len(ev) + 1})
            calcs.append(item["text"])
    missing = c.get("missing") if not c.get("sufficient") else ""
    return {"next": "generate", "evidence": ev, "calcs": calcs, "missing": missing or "",
            "trace": _t("check", t0, decision="enough" if c.get("sufficient") else "out of rounds / nothing new",
                        missing=c.get("missing"), calculations=calcs)}


def generate_node(s: AgentState) -> dict:
    t0 = time.time()
    fb = s.get("feedback", "")
    feedback = f"\nIMPORTANT - your previous answer was rejected: {fb}\nFix it: use only numbers from the evidence.\n" if fb else ""
    if s.get("missing"):
        feedback += (f"\nNOTE - a check of the evidence found this is MISSING: {s['missing']}\n"
                     "Say clearly that the reports available do not contain it. Do not substitute a figure "
                     "for another year, company or metric.\n")
    ans = llm(prompts.ANSWER.format(question=s["question"], evidence=render(s["evidence"]), feedback=feedback),
              max_tokens=900).strip()
    return {"answer": ans, "trace": _t("generate", t0, rewrite=bool(fb))}


def verify_node(s: AgentState) -> dict:
    t0 = time.time()
    r = check_answer(s["answer"], s["evidence"], s["question"])
    if not r["ok"] and not s.get("regenerated"):
        problems = []
        if r["unsupported"]:
            problems.append("these numbers are not in the evidence: " + ", ".join(r["unsupported"]))
        if r["bad_citations"]:
            problems.append("these citations do not exist: " + ", ".join(map(str, r["bad_citations"])))
        if r.get("no_citations"):
            problems.append("the answer cites no sources: put the evidence number [n] after each fact")
        return {"check": r, "regenerated": True, "feedback": "; ".join(problems), "next": "generate",
                "trace": _t("verify", t0, **r, decision="rewrite once")}
    answer = s["answer"]
    if not r["ok"]:   # still failing after one rewrite: keep the answer, but say so - never hide it
        answer += ("\n\n⚠ Not verified against the sources: " + ", ".join(
            r["unsupported"] + [f"[{c}]" for c in r["bad_citations"]] + (["no citations"] if r.get("no_citations") else [])))
    by_id = {e["id"]: e for e in s["evidence"]}
    sources = [f"[{i}] {by_id[i]['citation']}" for i in r["cited"]]
    return {"check": r, "answer": answer, "sources": sources, "next": "end", "trace": _t("verify", t0, **r)}


# ---------------------------------------------------------------- graph
@lru_cache(maxsize=1)
def build_graph():
    g = StateGraph(AgentState)
    for name, fn in [("plan", plan_node), ("refuse", refuse_node), ("retrieve", retrieve_node),
                     ("check", check_node), ("generate", generate_node), ("verify", verify_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", lambda s: "refuse" if s["plan"].get("type") in prompts.REFUSAL else "retrieve",
                            ["refuse", "retrieve"])
    g.add_edge("refuse", END)
    g.add_edge("retrieve", "check")
    g.add_conditional_edges("check", lambda s: s["next"], ["retrieve", "generate"])
    g.add_edge("generate", "verify")
    g.add_conditional_edges("verify", lambda s: END if s["next"] == "end" else "generate", ["generate", END])
    return g.compile()


def run(question: str) -> dict:
    t0 = time.time()
    out = build_graph().invoke({"question": question, "trace": []}, {"recursion_limit": 25})
    out["seconds"] = round(time.time() - t0, 2)
    return out


def rewrite_answer(state: dict, reason: str) -> dict:
    """Re-run ONLY the answer + number-check steps on the same evidence, with a judge's reason.
    Used by the grounding rail (src/guardrails/guard.py). No new search: the evidence was judged
    sufficient; the problem is how the answer used it. regenerated=True -> no second number rewrite."""
    # "missing" is dropped: the judge has read the evidence, and its reason may say the evidence DOES
    # contain what the check thought was missing (a false "not found" answer). The judge wins.
    s = {**state, "feedback": f"a grounding check found unsupported claims: {reason}", "regenerated": True,
         "missing": ""}
    s.update(generate_node(s))
    s["trace"] = state.get("trace", []) + s["trace"][-1:]
    out = verify_node(s)
    s.update({k: v for k, v in out.items() if k != "trace"})
    s["trace"] = s["trace"] + out["trace"]
    return s
