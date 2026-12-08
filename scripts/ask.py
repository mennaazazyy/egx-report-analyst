"""Ask the agent (or the plain RAG baseline) one question from the terminal.

    python scripts/ask.py "What was Madinet Masr's revenue in FY2024?"
    python scripts/ask.py --baseline "..."     # plain RAG, for comparison
    python scripts/ask.py --guarded "..."      # through the NeMo Guardrails input/output rails (Phase 6)
    python scripts/ask.py --trace "..."        # also print every step's log

Every run's full trace (plan, evidence, decisions, timings) is saved to data/traces/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import ROOT  # noqa: E402

TRACES = ROOT / "data" / "traces"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--guarded", action="store_true")
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()
    if a.baseline:
        from src.agent.baseline import run_baseline
        out = run_baseline(a.question)
    elif a.guarded:
        from src.guardrails.guard import guarded_answer
        out = guarded_answer(a.question)
    else:
        from src.agent.graph import run
        out = run(a.question)

    print("\n" + out["answer"])
    if out.get("sources"):
        print("\nSources:\n  " + "\n  ".join(out["sources"]))
    c = out.get("check", {})
    mode = "baseline" if a.baseline else "guarded" if a.guarded else "agent"
    if a.guarded:
        print(f"\nblocked by: {out.get('blocked_by')}" + "".join(f"\nWARNING: {w}" for w in out.get("warnings", [])))
    print(f"\n[{mode} | {out['seconds']}s | numbers checked: "
          f"{c.get('numbers_checked', 0)}, unsupported: {c.get('unsupported', [])}]")
    if a.trace and out.get("trace"):
        for t in out["trace"]:
            print(json.dumps(t, ensure_ascii=False)[:600])

    TRACES.mkdir(parents=True, exist_ok=True)
    f = TRACES / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{mode}.json"
    f.write_text(json.dumps({k: v for k, v in out.items()}, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
