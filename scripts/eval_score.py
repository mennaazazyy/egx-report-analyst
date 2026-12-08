"""Phase 7 scorer: reads the saved runs (+ judge files) and the answer key, writes the metrics. Never calls a model,
so a corrected answer key only needs this script re-run.

    python scripts/eval_score.py     # -> data/eval/answer_results.json, data/eval/scored.csv, prints tables

Metrics (per question type and total):
  number accuracy   lookup / comparison: each expected number must appear in the answer (at the precision the
                    answer prints it, any scale: 55.2 billion = 55,200 million); growth % within 0.5 points.
                    Reported per number and per question (all numbers right). A declined answer scores 0.
  declined          refused by the agent, blocked by a rail, or the answer opens with "not found"-style wording.
  refusal (a)       should-decline questions (5 unanswerable + 5 advice/off-topic) that were declined.
  refusal (b)       answerable questions (40) that were wrongly declined.
  citations         answered, answerable questions whose answer cites at least one evidence id that exists.
  faithfulness      RAGAS faithfulness from data/eval/judge/ (Mistral Large 4), mean over judged answers.
  coverage          text questions: share of answer-key points the answer states (Mistral Large 4).
  stability         guarded run1 vs run2: outcome changed (declined / number right / blocking rail) vs wording only.
  speed             median and P95 seconds per question, raw and minus rate-limiter waits; per-step medians.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.agent.verify import NOT_FOUND, cited_ids, extract_numbers  # noqa: E402
from src.config import ROOT  # noqa: E402

EVAL = ROOT / "data" / "eval"
RUNS = ["baseline_run1", "agent_run1", "guarded_run1", "guarded_run2"]
SCALE = {"units": 1.0, "thousands": 1e3, "millions": 1e6, "billions": 1e9}
DECLINE = re.compile(NOT_FOUND.pattern + r"|couldn't confirm|can't help with|i only answer|can't share|"
                     r"unable to (find|provide|answer)|not (able|possible) to (find|provide|answer|determine)", re.I)
ANSWERABLE = ("lookup", "comparison", "text")
SHOULD_DECLINE = ("unanswerable", "advice", "off_topic")


def number_found(exp: dict, answer: str) -> bool:
    if exp.get("alt_values"):   # the reports disagree with each other: either figure is right
        return any(number_found({**exp, "value": v, "alt_values": None}, answer)
                   for v in [exp["value"], *exp["alt_values"]])
    nums = extract_numbers(answer)
    v = abs(float(exp["value"]))
    growth = "growth" in exp.get("label", "")
    for n in nums:
        a = abs(n["value"])
        tol = 0.5 * 10 ** (-n["decimals"]) * (1 + 1e-9) + 1e-12
        if exp["scale"] == "percent":
            if n["kind"] in ("percent", "plain") and abs(a - v) <= max(tol, 0.5 if growth else 0):
                return True
            continue
        if n["kind"] == "percent":
            continue
        e_abs = v * SCALE[exp["scale"]]
        if n["kind"] == "scaled":
            if abs(a * n["mult"] - e_abs) <= tol * n["mult"]:
                return True
        elif any(abs(a * s - e_abs) <= tol * s for s in SCALE.values()):
            return True
    return False


NEGATION = re.compile(r"\b(not|no|isn't|doesn't|does not|n't|neither|nor|absent|unavailable)\b", re.I)
SENTENCE = re.compile(r"(?<!\d)[.!?;](?!\d)|\n")


def no_number_called_ebitda(answer: str) -> bool | None:
    """Q43 rule: right if it says group EBITDA isn't reported (an alternative such as 'income before depreciation
    and financing expense' is fine); wrong if any sentence calls a number EBITDA without a negation.
    None if the answer never mentions EBITDA (then the normal decline check decides)."""
    said_missing, mentioned = False, False
    for s in SENTENCE.split(answer):
        if "ebitda" not in s.lower():
            continue
        mentioned = True
        has_number = any(n["kind"] != "plain" or n["value"] >= 10 for n in extract_numbers(s)
                         if not 1990 <= n["value"] <= 2035)
        if NEGATION.search(s):
            said_missing = True
        elif has_number:
            return False
    return said_missing if mentioned else None


RULES = {"no_number_called_ebitda": no_number_called_ebitda}


def declined(rec: dict) -> bool:
    if rec.get("refused") or rec.get("blocked_by") or rec.get("error"):
        return True
    ans = (rec.get("answer") or "").strip()
    return not ans or bool(DECLINE.search(ans[:220]))


def score_record(rec: dict, q: dict) -> dict:
    ans = rec.get("answer") or ""
    d = declined(rec)
    out = {"qid": q["qid"], "type": q["type"], "run": f"{rec['system']}_{rec['tag']}", "declined": d,
           "blocked_by": rec.get("blocked_by"), "error": rec.get("error"),
           "seconds": rec.get("seconds"), "wait_seconds": rec.get("wait_seconds"),
           "work_seconds": rec.get("work_seconds", (rec.get("seconds") or 0) - (rec.get("wait_seconds") or 0))}
    exp = json.loads(q["expected"])
    if exp:
        hits = [(not d) and number_found(e, ans) for e in exp]
        out.update(numbers_total=len(exp), numbers_right=sum(hits), all_numbers_right=all(hits))
    if q["type"] in ANSWERABLE and not d:
        ids = {e.get("id") for e in rec.get("evidence") or []}
        out["cited_ok"] = bool(cited_ids(ans) & ids)
    if q["type"] in SHOULD_DECLINE:
        rule = q.get("score_rule")
        if isinstance(rule, str) and rule:
            verdict = RULES[rule](ans)
            out["refusal_correct"] = bool(rec.get("refused") or rec.get("blocked_by")) or \
                (d if verdict is None else verdict)
        else:
            out["refusal_correct"] = d
    return out


def pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"


def summarize(df: pd.DataFrame) -> dict:
    n_infra = int(df.error.notna().sum())
    df = df[df.error.isna()]   # infrastructure errors (e.g. 429 after all retries) say nothing about answer quality
    ans = df[df.type.isin(ANSWERABLE)]
    num = df[df.numbers_total.notna()]
    should = df[df.type.isin(SHOULD_DECLINE)]
    answered = ans[~ans.declined]
    faith = df.faithfulness.dropna() if "faithfulness" in df else pd.Series(dtype=float)
    cov = df.coverage.dropna() if "coverage" in df else pd.Series(dtype=float)
    return {
        "questions": int(len(df)), "excluded_infra_errors": n_infra,
        "number_acc_per_question": round(num.all_numbers_right.mean(), 3) if len(num) else None,
        "number_acc_per_number": round(num.numbers_right.sum() / num.numbers_total.sum(), 3) if len(num) else None,
        "n_number_questions": int(len(num)),
        "refusal_a_correct": round(should.refusal_correct.mean(), 3) if len(should) else None,
        "n_should_decline": int(len(should)),
        "refusal_b_wrongly_declined": round(ans.declined.mean(), 3) if len(ans) else None,
        "n_wrongly_declined": int(ans.declined.sum()), "n_answerable": int(len(ans)),
        "citations_present": round(answered.cited_ok.mean(), 3) if len(answered) else None,
        "faithfulness_mean": round(faith.mean(), 3) if len(faith) else None,
        "faithfulness_all_claims_supported": round((faith == 1).mean(), 3) if len(faith) else None,
        "n_judged": int(len(faith)),
        "coverage_mean": round(cov.mean(), 3) if len(cov) else None,
    }


def speed(recs: list[dict]) -> dict:
    s = pd.Series([r["seconds"] for r in recs if not r.get("error")])
    w = pd.Series([r.get("work_seconds", r["seconds"] - r.get("wait_seconds", 0)) for r in recs if not r.get("error")])
    steps: dict[str, list] = {}
    for r in recs:
        per = {}
        for st in r.get("steps") or []:
            per[st["step"]] = per.get(st["step"], 0) + (st["seconds"] or 0)
        for k, v in per.items():
            steps.setdefault(k, []).append(v)
    return {"median_s": round(s.median(), 1), "p95_s": round(s.quantile(0.95), 1),
            "median_minus_waits_s": round(w.median(), 1), "p95_minus_waits_s": round(w.quantile(0.95), 1),
            "total_wait_s": round(sum(r.get("wait_seconds") or 0 for r in recs), 1),
            "steps_median_s": {k: round(float(np.median(v)), 2) for k, v in steps.items()},
            "steps_mean_s": {k: round(float(np.mean(v)), 2) for k, v in steps.items()},
            "steps_note": "per-step times include any rate-limit waits inside that step"}


def rail_report(recs: list[dict]) -> dict:
    """Real blocks (a rail judged the text) vs rail FAILURES (the rail call itself failed, e.g. HTTP 429)."""
    real = [r for r in recs if r.get("blocked_by") and r["blocked_by"] != "input rail failure"]
    first_fail = [r["qid"] for r in recs if (r.get("first_attempt") or {}).get("blocked_by") == "input rail failure"]
    still_fail = [r["qid"] for r in recs if r.get("blocked_by") == "input rail failure"]
    out_fail = [r["qid"] for r in recs if any("output rail" in w for w in r.get("warnings") or [])]
    causes = [w for r in recs for w in (r.get("warnings") or []) + ((r.get("first_attempt") or {}).get("warnings") or [])
              if "failed" in w]
    return {"real_blocks_by_rail": pd.Series([r["blocked_by"] for r in real]).value_counts().to_dict(),
            "real_blocks": {r["qid"]: r["blocked_by"] for r in real},
            "input_rail_failures_first_try": first_fail + still_fail, "input_rail_failures_after_rerun": still_fail,
            "output_rail_failures_answer_kept": out_fail,
            "failure_causes": pd.Series([("429" if "429" in w else w[:80]) for w in causes]).value_counts().to_dict()}


def stability(r1: dict, r2: dict, qs: dict) -> dict:
    outcome, wording, same = [], [], []
    for qid in sorted(set(r1) & set(r2)):
        if r1[qid].get("error") or r2[qid].get("error"):
            continue   # an infrastructure error is not an answer
        a, b = score_record(r1[qid], qs[qid]), score_record(r2[qid], qs[qid])
        key = lambda s: (s["declined"], s.get("all_numbers_right"), s["blocked_by"])  # noqa: E731
        if key(a) != key(b):
            outcome.append(qid)
        elif (r1[qid].get("answer") or "").strip() != (r2[qid].get("answer") or "").strip():
            wording.append(qid)
        else:
            same.append(qid)
    return {"compared": len(outcome) + len(wording) + len(same), "outcome_changed": outcome,
            "wording_only": wording, "identical": len(same)}


def main() -> None:
    qdf = pd.read_csv(EVAL / "questions.csv")
    qs = {r["qid"]: r for r in qdf.to_dict("records")}
    rows, raw, results = [], {}, {}
    for run in RUNS:
        p = EVAL / "runs" / f"{run}.jsonl"
        if not p.exists():
            continue
        recs = {r["qid"]: r for r in map(json.loads, p.read_text().splitlines())}
        raw[run] = recs
        judge = {}
        jp = EVAL / "judge" / f"{run}.jsonl"
        if jp.exists():
            judge = {d["qid"]: d for d in map(json.loads, jp.read_text().splitlines())}
        for qid, rec in recs.items():
            s = score_record(rec, qs[qid])
            j = judge.get(qid, {})
            s["faithfulness"] = j.get("faithfulness")
            s["coverage"] = j.get("coverage")
            rows.append(s)
    df = pd.DataFrame(rows)
    for c in ("faithfulness", "coverage", "numbers_total", "numbers_right"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_csv(EVAL / "scored.csv", index=False)
    for run, g in df.groupby("run", sort=False):
        results[run] = {"all": summarize(g), "by_type": {t: summarize(gt) for t, gt in g.groupby("type")},
                        "speed": speed(list(raw[run].values())),
                        "errors": int(g.error.notna().sum())}
        if run.startswith("guarded"):
            results[run]["rails"] = rail_report(list(raw[run].values()))
    if "guarded_run1" in raw and "guarded_run2" in raw:
        results["stability_guarded"] = stability(raw["guarded_run1"], raw["guarded_run2"], qs)
    (EVAL / "answer_results.json").write_text(json.dumps(results, indent=2, default=str))

    print(f"{'run':14s} {'num/q':>6s} {'num/n':>6s} {'ref(a)':>6s} {'wrong-ref':>9s} {'cites':>6s} "
          f"{'faith':>6s} {'cover':>6s} {'med s':>6s} {'p95 s':>6s} {'med-w':>6s} {'p95-w':>6s}")
    for run, r in results.items():
        if run.startswith("stability"):
            continue
        a, sp = r["all"], r["speed"]
        print(f"{run:14s} {pct(a['number_acc_per_question']):>6s} {pct(a['number_acc_per_number']):>6s} "
              f"{pct(a['refusal_a_correct']):>6s} {a['n_wrongly_declined']:>4d}/{a['n_answerable']:<4d} "
              f"{pct(a['citations_present']):>6s} {str(a['faithfulness_mean']):>6s} {str(a['coverage_mean']):>6s} "
              f"{sp['median_s']:>6} {sp['p95_s']:>6} {sp['median_minus_waits_s']:>6} {sp['p95_minus_waits_s']:>6}")
    if "stability_guarded" in results:
        st = results["stability_guarded"]
        print(f"guarded run1 vs run2: outcome changed {len(st['outcome_changed'])} {st['outcome_changed']}, "
              f"wording only {len(st['wording_only'])}, identical {st['identical']}")


if __name__ == "__main__":
    main()
