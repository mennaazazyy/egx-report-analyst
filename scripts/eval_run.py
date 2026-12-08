"""Phase 7 runner: run the 50 eval questions through each system and save the RAW outputs (no scoring here).

    python scripts/eval_run.py                       # baseline, agent, guarded run1, guarded run2
    python scripts/eval_run.py --runs agent:run1     # one system

One question at a time (so latency is not shared between questions). Each record keeps the answer, sources,
evidence, the agent's own checks, per-step times, wall-clock seconds, and seconds spent waiting for the
shared rate limiter. Output: data/eval/runs/<system>_<tag>.jsonl. Resumable: finished questions are skipped,
questions that raised an error are retried.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import ROOT  # noqa: E402
from src.retrieval.embed import _limiter  # noqa: E402

RUNS = ROOT / "data" / "eval" / "runs"
QUESTIONS = ROOT / "data" / "eval" / "questions.csv"


def system_fn(name: str):
    if name == "baseline":
        from src.agent.baseline import run_baseline
        return run_baseline
    if name == "agent":
        from src.agent.graph import run
        return run
    if name == "guarded":
        from src.guardrails.guard import guarded_answer
        return guarded_answer
    raise ValueError(name)


def slim_evidence(ev: list[dict]) -> list[dict]:
    keep = ("id", "kind", "text", "citation", "source_file", "page", "numbers", "chunk_id")
    return [{k: e.get(k) for k in keep if k in e} for e in ev or []]


def record(qid: str, system: str, tag: str, question: str, out: dict, wall: float, waited: float) -> dict:
    return {"qid": qid, "system": system, "tag": tag, "question": question,
            "answer": out.get("answer", ""), "sources": out.get("sources", []),
            "refused": bool(out.get("refused")), "blocked_by": out.get("blocked_by"),
            "warnings": out.get("warnings", []), "check": out.get("check", {}),
            "plan": out.get("plan"), "evidence": slim_evidence(out.get("evidence")),
            "steps": [{"step": t.get("step"), "seconds": t.get("seconds")} for t in out.get("trace", [])],
            "seconds": round(wall, 2), "wait_seconds": waited, "work_seconds": round(wall - waited, 2),
            "error": None}


def run_one(system: str, tag: str, qs: pd.DataFrame, retry_rail_failures: bool = False) -> None:
    path = RUNS / f"{system}_{tag}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[r["qid"]] = r
    fn = system_fn(system)
    for q in qs.itertuples():
        old = done.get(q.qid)
        rail_failed = bool(old) and old.get("blocked_by") == "input rail failure" and "first_attempt" not in old
        if old and not old["error"] and not (retry_rail_failures and rail_failed):
            continue
        t0, m0 = time.time(), time.monotonic()
        try:
            out = fn(q.question)
            rec = record(q.qid, system, tag, q.question, out, time.time() - t0, _limiter.waited_since(m0))
        except Exception as e:  # keep going; the error is part of the result
            rec = {"qid": q.qid, "system": system, "tag": tag, "question": q.question, "answer": "",
                   "seconds": round(time.time() - t0, 2), "wait_seconds": _limiter.waited_since(m0),
                   "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}
        if retry_rail_failures and rail_failed:   # keep the failed try so the count stays visible
            rec["first_attempt"] = {k: old.get(k) for k in ("blocked_by", "warnings", "seconds", "wait_seconds")}
        done[q.qid] = rec
        # rewrite the whole file so a retried question replaces its old error line
        path.write_text("".join(json.dumps(done[k], default=str) + "\n" for k in sorted(done)))
        flag = "ERROR " + rec["error"][:80] if rec["error"] else ("refused" if rec.get("refused") else "")
        print(f"{system}:{tag} {q.qid} {rec['seconds']:6.1f}s (wait {rec['wait_seconds']:.1f}s) {flag}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="baseline:run1,agent:run1,guarded:run1,guarded:run2")
    ap.add_argument("--only", help="comma-separated qids (debug)")
    ap.add_argument("--retry-rail-failures", action="store_true",
                    help="re-run (once) questions refused because an input rail call failed (e.g. HTTP 429)")
    a = ap.parse_args()
    qs = pd.read_csv(QUESTIONS)
    if a.only:
        qs = qs[qs.qid.isin(a.only.split(","))]
    RUNS.mkdir(parents=True, exist_ok=True)
    for spec in a.runs.split(","):
        system, tag = spec.split(":")
        t0 = time.time()
        run_one(system, tag, qs, a.retry_rail_failures)
        print(f"== {spec} finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
