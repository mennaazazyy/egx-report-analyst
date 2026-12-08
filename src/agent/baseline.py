"""Plain RAG baseline for Phase 7 ("plain RAG vs agent"): search top 5 -> answer. Nothing else.

Same search, same answer prompt, same model as the agent, so a difference in the results comes from
the agent's extra steps (planning, the key-numbers table, re-search, calculation, verify + rewrite).
The number check runs too, but only to MEASURE; it never triggers a rewrite here.
"""
from __future__ import annotations

import time

from src.agent import prompts
from src.agent.graph import llm, render
from src.agent.tools import search_reports
from src.agent.verify import check_answer


def run_baseline(question: str, k: int = 5) -> dict:
    t0 = time.time()
    ev = [{**e, "id": i} for i, e in enumerate(search_reports(question, k=k), start=1)]
    answer = llm(prompts.ANSWER.format(question=question, evidence=render(ev), feedback=""), max_tokens=900).strip()
    r = check_answer(answer, ev, question)
    by_id = {e["id"]: e for e in ev}
    return {"question": question, "answer": answer, "evidence": ev, "check": r,
            "sources": [f"[{i}] {by_id[i]['citation']}" for i in r["cited"]],
            "seconds": round(time.time() - t0, 2)}
