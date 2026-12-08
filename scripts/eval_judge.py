"""Phase 7 LLM-judged metrics (runs in the separate .venv-eval, which has RAGAS; the agent's venv is untouched).

    .venv-eval/bin/python scripts/eval_judge.py              # judges baseline_run1, agent_run1, guarded_run1
    .venv-eval/bin/python scripts/eval_judge.py --test 1     # try one answer

Judge model: Mistral Large 4 (JUDGE_EVAL_MODEL), a different model family from the systems being judged
(Nemotron), so the judge doesn't share the answer model's blind spots.

1. Faithfulness = RAGAS 0.4 Faithfulness, run step by step so every claim and verdict is kept:
   RAGAS statement prompt (split the answer into atomic claims) -> RAGAS NLI prompt (1 = the claim can be
   inferred from the evidence, 0 = not) -> score = supported claims / all claims. Same prompts, same formula
   as Faithfulness.ascore(). Evidence = everything the system retrieved for that question (table rows, report
   chunks, calculations). Only answered questions (lookup / comparison / text, not refused or blocked).
2. Key-point coverage (text questions): which of the answer key's points the answer states.

Output: data/eval/judge/<run>.jsonl (one line per question; resumable).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import certifi
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
EVAL = ROOT / "data" / "eval"
MODEL = os.getenv("JUDGE_EVAL_MODEL", "mistralai/mistral-large-4-1t-a52b")
PER_MINUTE = 10   # Dec 8, 2026: the key was blocked (account-level 429) after heavy use; stay well under
CONCURRENCY = 6
ANSWERABLE = {"lookup", "comparison", "text"}


class Limiter:
    def __init__(self, per_minute: int):
        self.calls: list[float] = []
        self.lock = asyncio.Lock()
        self.per_minute = per_minute

    async def wait(self):
        async with self.lock:
            now = time.monotonic()
            self.calls = [c for c in self.calls if now - c < 60]
            if len(self.calls) >= self.per_minute:
                await asyncio.sleep(60 - (now - self.calls[0]) + 0.1)
            self.calls.append(time.monotonic())


class KeyPoint(BaseModel):
    point: str = Field(..., description="the key point, copied from the list")
    covered: int = Field(..., description="1 if the answer states this point (wording may differ), else 0")
    reason: str = Field(..., description="one short sentence")


class Coverage(BaseModel):
    points: list[KeyPoint]


COVERAGE_PROMPT = """You grade an answer against an answer key.
Split the answer key into its separate key points (each distinct fact or driver; keep numbers inside their point).
For each key point, decide if the ANSWER states it. Different wording is fine; a point is covered only if its
substance is there (a number must match after rounding). Ignore extra content in the answer.

Question: {question}
Answer key: {key}
Answer: {answer}

Return JSON: {{"points": [{{"point": ..., "covered": 0 or 1, "reason": ...}}]}}"""


def make_llm(model: str = MODEL):
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    client = AsyncOpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.environ["NVIDIA_API_KEY"],
                         timeout=600, max_retries=4)
    # Mistral Large 4 on this API always reasons first; "low" effort cuts a call from ~150 s to ~50 s
    # (thinking-off flags are ignored; "none"/"minimal" return HTTP 400). Room for reasoning + JSON.
    extra = {"reasoning_effort": "low"} if model.startswith("mistralai/") else {}
    return llm_factory(model, client=client, max_tokens=8000, temperature=0, **extra)


def evidence_texts(rec: dict) -> list[str]:
    return [f"[{e.get('id')}] {e.get('citation', '')}\n{e.get('text', '')}" for e in rec.get("evidence") or []]


async def judge_one(metric, llm, lim: Limiter, rec: dict, q: dict) -> dict:
    out = {"qid": rec["qid"], "run": f"{rec['system']}_{rec['tag']}", "type": q["type"], "error": None}
    ctx = evidence_texts(rec)
    if not ctx:
        return {**out, "faithfulness": None, "skip": "no evidence"}
    try:
        await lim.wait()
        statements = await metric._create_statements(rec["question"], rec["answer"])
        if statements:
            await lim.wait()
            verdicts = await metric._create_verdicts(statements, "\n\n".join(ctx))
            claims = [v.model_dump() for v in verdicts.statements]
            out["faithfulness"] = metric._compute_score(verdicts)
        else:
            claims, out["faithfulness"] = [], None
        out["claims"] = claims
        if q["type"] == "text" and isinstance(q.get("key_points"), str):
            await lim.wait()
            cov = await llm.agenerate(COVERAGE_PROMPT.format(question=rec["question"], key=q["key_points"],
                                                             answer=rec["answer"]), Coverage)
            pts = [p.model_dump() for p in cov.points]
            out["key_points"] = pts
            out["coverage"] = sum(p["covered"] for p in pts) / len(pts) if pts else None
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return out


def to_judge(run: str, qs: dict, only: set | None = None) -> list[dict]:
    recs = [json.loads(l) for l in (EVAL / "runs" / f"{run}.jsonl").read_text().splitlines()]
    if only is not None:   # judge-agreement test: chosen answers, whatever their type
        return [r for r in recs if r["qid"] in only and r.get("answer")]
    return [r for r in recs if not r.get("error") and qs[r["qid"]]["type"] in ANSWERABLE
            and not r.get("refused") and not r.get("blocked_by") and r.get("answer")]


async def main_async(runs: list[str], test: int | None, model: str = MODEL, per_minute: int = PER_MINUTE,
                     picks: dict | None = None, outdir: str = "judge") -> None:
    from ragas.metrics.collections import Faithfulness
    qs = {r["qid"]: r for r in pd.read_csv(EVAL / "questions.csv").to_dict("records")}
    llm = make_llm(model)
    metric = Faithfulness(llm=llm)
    lim, sem = Limiter(per_minute), asyncio.Semaphore(CONCURRENCY)
    (EVAL / outdir).mkdir(parents=True, exist_ok=True)
    for run in runs:
        path = EVAL / outdir / f"{run}.jsonl"
        done = {}
        if path.exists() and not test:
            done = {d["qid"]: d for d in map(json.loads, path.read_text().splitlines()) if not d.get("error")}
        only = picks.get(run) if picks is not None else None
        todo = [r for r in to_judge(run, qs, only) if r["qid"] not in done][: test or None]

        async def go(r):
            async with sem:
                t0 = time.time()
                d = await judge_one(metric, llm, lim, r, qs[r["qid"]])
                d["judge_seconds"] = round(time.time() - t0, 1)
                print(f"{run} {r['qid']} faith={d.get('faithfulness')} cov={d.get('coverage')} "
                      f"{d['judge_seconds']}s {d['error'] or ''}", flush=True)
                return d

        for d in await asyncio.gather(*(go(r) for r in todo)):
            done[d["qid"]] = d
        if test:
            print(json.dumps(list(done.values())[0], indent=1)[:3000])
            return
        path.write_text("".join(json.dumps(done[k]) + "\n" for k in sorted(done)))
        print(f"== {run}: {len(done)} judged, {sum(1 for d in done.values() if d['error'])} errors", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="baseline_run1,agent_run1,guarded_run1")
    ap.add_argument("--test", type=int)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--per-minute", type=int, default=PER_MINUTE)
    ap.add_argument("--picks", help="judge-agreement test: run:qid,run:qid,... (overrides --runs)")
    ap.add_argument("--outdir", default="judge", help="folder under data/eval/")
    a = ap.parse_args()
    picks, runs = None, a.runs.split(",")
    if a.picks:
        picks = {}
        for x in a.picks.split(","):
            run, qid = x.split(":")
            picks.setdefault(run, set()).add(qid)
        runs = list(picks)
    asyncio.run(main_async(runs, a.test, a.model, a.per_minute, picks, a.outdir))


if __name__ == "__main__":
    main()
