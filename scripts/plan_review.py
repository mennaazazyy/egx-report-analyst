"""Phase 4, step 3a: risk-based review plan.

    python scripts/plan_review.py

1. Second check: the Ultra model re-checks every row that PASSED the auto-check
   (right fiscal-year column? full year, not Q4?). Answers cached in data/processed/verify/ (resumable).
2. Groups -> data/review_plan.csv:
     failed_autocheck      auto-check failed                          -> human reviews ALL
     flagged_second_check  passed auto-check, Ultra disagrees         -> human reviews ALL
     random_sample         30 random rows of passed + Ultra agrees    -> human reviews (estimates the next group)
     auto_verified         the rest of passed + Ultra agrees          -> accepted without human review
     not_found             LLM found nothing                          -> optional --missing pass
"""
from __future__ import annotations

import json
import random
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED, ROOT  # noqa: E402
from src.financials.verify import check_row, is_agreement  # noqa: E402

DRAFT = ROOT / "data" / "financials_draft.csv"
PLAN = ROOT / "data" / "review_plan.csv"
CACHE = DATA_PROCESSED / "verify"
SAMPLE_SIZE, SEED, WORKERS = 30, 42, 4


def second_check(rows: pd.DataFrame) -> dict[str, dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    results, todo = {}, []
    for _, r in rows.iterrows():
        f = CACHE / f"{r['row_id']}.json"
        if f.exists():
            cached = json.loads(f.read_text())
            # re-apply the CURRENT agreement rule to the cached answer (no API call needed)
            results[r["row_id"]] = {**cached, "agree": is_agreement(cached, r["llm_value_raw"])}
        else:
            todo.append(r.to_dict())
    print(f"Second check (Ultra): {len(rows)} passed rows, {len(results)} cached, {len(todo)} to check")
    with ThreadPoolExecutor(WORKERS) as ex:
        futures = {ex.submit(check_row, r): r["row_id"] for r in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            rid, res = futures[fut], fut.result()
            if "checker error" not in res.get("reason", ""):   # don't cache errors: retry them next run
                (CACHE / f"{rid}.json").write_text(json.dumps(res, ensure_ascii=False))
            results[rid] = res
            mark = "agree   " if res["agree"] else "DISAGREE"
            print(f"  [{i}/{len(todo)}] {mark} {rid}: {res.get('reason', '')[:90]}", flush=True)
    return results


def main() -> None:
    df = pd.read_csv(DRAFT)
    drafted = df[df["auto_check"] != "not_found"]
    passed = drafted[drafted["auto_check"] == "ok"]
    checks = second_check(passed)

    agreed = sorted(rid for rid in passed["row_id"] if checks[rid]["agree"])   # sorted -> sample is reproducible
    sample = set(random.Random(SEED).sample(agreed, min(SAMPLE_SIZE, len(agreed))))

    def group(r) -> str:
        if r["auto_check"] == "not_found":
            return "not_found"
        if r["auto_check"] != "ok":
            return "failed_autocheck"
        if not checks[r["row_id"]]["agree"]:
            return "flagged_second_check"
        return "random_sample" if r["row_id"] in sample else "auto_verified"

    plan = pd.DataFrame({
        "row_id": df["row_id"],
        "review_group": df.apply(group, axis=1),
        "auto_check": df["auto_check"],
        "second_check": df["row_id"].map(lambda rid: ("agree" if checks[rid]["agree"] else "disagree")
                                         if rid in checks else "not_run"),
        "second_check_value": df["row_id"].map(lambda rid: checks.get(rid, {}).get("value_for_target_period")),
        "second_check_reason": df["row_id"].map(lambda rid: checks.get(rid, {}).get("reason")),
    })
    plan.to_csv(PLAN, index=False)

    counts = plan["review_group"].value_counts()
    human = counts.get("failed_autocheck", 0) + counts.get("flagged_second_check", 0) + counts.get("random_sample", 0)
    print(f"\nWrote {PLAN.name}:")
    for g in ("failed_autocheck", "flagged_second_check", "random_sample", "auto_verified", "not_found"):
        print(f"  {g:<22} {counts.get(g, 0):>4}")
    print(f"Your review list: {human} rows (instead of {len(drafted)})")


if __name__ == "__main__":
    main()
