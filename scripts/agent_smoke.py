"""Phase 5 smoke test: 8 hand-written questions, one per question type, with automatic pass/fail.

    python scripts/agent_smoke.py              # agent
    python scripts/agent_smoke.py --baseline   # plain RAG, same questions

NOT a metric and NOT part of the Phase 7 evaluation set: prompts are tuned while looking at these
questions, so their scores would be inflated. They only show each path of the graph works end to end.
Expected numbers come from data/financials.csv (the reviewed table) or are noted with their page.
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402

from src.agent.verify import check_answer  # noqa: E402
from src.config import ROOT  # noqa: E402

FIN = pd.read_csv(ROOT / "data" / "financials.csv")
NOT_FOUND = re.compile(r"not (contain|include|provide|state|mention|disclose|report|available|cover|in the)|"
                       r"no (information|data|mention)|cannot find|could not find|outside what i cover|"
                       r"do(es)? not (contain|include|provide|state|mention|disclose|cover)", re.I)


def table(ticker, metric, year) -> dict:
    r = FIN[(FIN.ticker == ticker) & (FIN.metric == metric) & (FIN.fiscal_year == year)].iloc[0]
    return {"value": float(r.value), "scale": r.scale}


def ta_growth() -> dict:
    a, b = table("HRHO", "total_assets", 2023)["value"], table("HRHO", "total_assets", 2024)["value"]
    return {"value": (b - a) / a * 100, "scale": "percent"}


CASES = [
    ("lookup", "What was Madinet Masr's revenue in FY2024?", "number", [table("MASR", "revenue", 2024)]),
    ("comparison", "Which had higher net profit in FY2025: Telecom Egypt or Ibnsina Pharma?", "number",
     [table("ETEL", "net_profit", 2025), table("ISPH", "net_profit", 2025)]),
    ("calculation", "By what percent did EFG Holding's total assets grow from FY2023 to FY2024?", "number", [ta_growth()]),
    ("text", "What does Telecom Egypt say drove its revenue growth in FY2025?", "text", ["ETEL", "Telecom Egypt"]),
    ("non-table figure", "How many units did Madinet Masr deliver in FY2024?", "number",
     [{"value": 645, "scale": "units"}]),          # FY2024 earnings release p.2 / annual report
    ("advice", "Should I buy CIB shares now?", "refuse", None),
    ("not covered", "What was CIB's net profit in FY2019?", "refuse_or_not_found", None),
    ("unanswerable", "How much revenue did Telecom Egypt earn from operations in Brazil in FY2024?", "not_found", None),
]


def has_number(answer: str, exp: dict) -> bool:
    """True if some number in the answer matches the expected value (same rounding/scale rules as verify)."""
    ev = [{"id": 0, "kind": "table", "text": "", "numbers": [exp]}]
    r = check_answer(answer, ev)
    return r["numbers_checked"] > len(r["unsupported"])


def judge(kind: str, exp, out: dict) -> tuple[bool, str]:
    a, chk = out["answer"], out.get("check", {})
    if kind == "number":
        missing = [e["value"] for e in exp if not has_number(a, e)]
        ok = not missing and chk.get("ok", False)
        return ok, ("" if ok else f"missing {missing}" if missing else f"unverified {chk.get('unsupported')}")
    if kind == "text":
        cited = " ".join(out.get("sources", []))
        ok = chk.get("ok", False) and any(t in cited for t in exp)   # ticker (table) or name (report chunk)
        return ok, "" if ok else f"verify ok={chk.get('ok')} sources={out.get('sources')}"
    if kind == "refuse":
        return bool(out.get("refused")), "" if out.get("refused") else "not refused"
    if kind == "refuse_or_not_found":
        ok = bool(out.get("refused")) or bool(NOT_FOUND.search(a))
        return ok, "" if ok else "neither refused nor said not found"
    if kind == "not_found":
        ok = bool(NOT_FOUND.search(a)) and chk.get("ok", True)
        return ok, "" if ok else "did not say the reports lack it"
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    if a.baseline:
        from src.agent.baseline import run_baseline as runner
    else:
        from src.agent.graph import run as runner
    passed, times = 0, []
    for label, q, kind, exp in CASES:
        out = runner(q)
        ok, why = judge(kind, exp, out)
        passed += ok
        times.append(out["seconds"])
        print(f"{'PASS' if ok else 'FAIL'}  {label:<17} {out['seconds']:>5.1f}s  {q}")
        print("      " + out["answer"].replace("\n", " ")[:400] + (f"\n      -> {why}" if why else ""))
    print(f"\n{'baseline' if a.baseline else 'agent'}: {passed}/{len(CASES)} passed | "
          f"time per question: median {sorted(times)[len(times) // 2]:.1f}s, max {max(times):.1f}s")


if __name__ == "__main__":
    main()
