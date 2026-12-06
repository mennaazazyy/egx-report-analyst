"""Phase 4, step 4: reviewed rows -> data/financials.csv + data/financials.db + extraction accuracy.

    python scripts/build_financials_db.py

Reviewed rows with a value + auto-verified rows go in. The "verification" column says who checked each:
human (Menna), claude (Claude checked the page image) or auto (number on page + Ultra second check).
Rows Claude marked needs_human stay out until a human decides them.
Every final number is checked once more against the
PDF page it cites (this also catches typos in manual corrections), and every series is checked for
values that jump more than 10x between consecutive years for the same company and metric (a scale error
signal: thousands stored as units, or the reverse). Hits go in the jump_flag column.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import ROOT  # noqa: E402
from src.financials.db import DB_PATH  # noqa: E402
from src.financials.checks import JUMP_FACTOR, jump_labels, year_jumps  # noqa: E402
from src.financials.extract import auto_check, load_metrics, parse_number, value_in_millions  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from review_financials import DRAFT, PLAN, load_reviews, print_stats, stats  # noqa: E402

VERIFICATION = {"human": "human", "claude": "claude (page image checked)"}

FINAL = ROOT / "data" / "financials.csv"
ACCURACY = ROOT / "data" / "extraction_accuracy.json"
HAS_VALUE = {"correct", "wrong_value", "wrong_unit", "wrong_page", "found_by_human"}


def main() -> None:
    draft = pd.read_csv(DRAFT).set_index("row_id")
    reviews = pd.DataFrame(load_reviews().values())
    if reviews.empty:
        sys.exit("No reviews yet -> run scripts/review_financials.py first")
    rows = reviews[reviews["verdict"].isin(HAS_VALUE)].copy()
    pending = reviews.loc[reviews["verdict"] == "needs_human", "row_id"].tolist()
    if pending:
        print(f"⚠ {len(pending)} rows still need a human decision and are left out: {', '.join(pending)}")
        print("  -> python scripts/review_financials.py --claude-flags")

    out = []
    for _, r in rows.iterrows():
        d = draft.loc[r["row_id"]]
        page = int(float(r["page"]))
        value = parse_number(r["value_raw"])
        problems = auto_check(r["value_raw"], "", r["source_file"], page)
        out.append({
            "ticker": d["ticker"], "company": d["company"], "sector": d["sector"],
            "fiscal_year": int(d["fiscal_year"]), "metric": d["metric"],
            "value": value, "value_raw": r["value_raw"], "currency": r["currency"], "scale": r["scale"],
            "value_mn": value_in_millions(value, r["scale"]),
            "source_file": r["source_file"], "page": page, "source_note": d["source_note"],
            "llm_quote": d["llm_quote"] if r["verdict"] == "correct" else "",
            "review_verdict": r["verdict"], "verification": VERIFICATION[r["reviewer"]],
            "final_check": "; ".join(problems) or "ok",
        })

    # Auto-verified rows: passed the auto-check AND the Ultra second check, not in the random sample.
    # They enter with the LLM's values and are labelled so nobody mistakes them for human-checked rows.
    plan = pd.read_csv(PLAN)
    reviewed = set(reviews["row_id"])
    for rid in plan.loc[plan["review_group"] == "auto_verified", "row_id"]:
        if rid in reviewed:          # a human looked at it anyway -> the human verdict above wins
            continue
        d = draft.loc[rid]
        page = int(d["llm_page"])
        out.append({
            "ticker": d["ticker"], "company": d["company"], "sector": d["sector"],
            "fiscal_year": int(d["fiscal_year"]), "metric": d["metric"],
            "value": d["llm_value"], "value_raw": d["llm_value_raw"], "currency": d["llm_currency"],
            "scale": d["llm_scale"], "value_mn": value_in_millions(d["llm_value"], d["llm_scale"]),
            "source_file": d["llm_source_file"], "page": page, "source_note": d["source_note"],
            "llm_quote": d["llm_quote"], "review_verdict": "auto_verified",
            "verification": "auto (number on page + Ultra second check)",
            "final_check": "; ".join(auto_check(d["llm_value_raw"], "", d["llm_source_file"], page)) or "ok",
        })
    df = pd.DataFrame(out).sort_values(["ticker", "fiscal_year", "metric"])
    print("Final rows by verification:", df["verification"].value_counts().to_dict())

    bad = df[df["final_check"] != "ok"]
    if len(bad):
        print(f"⚠ {len(bad)} final rows whose number is NOT on the cited page (typo in a correction?):")
        print(bad[["ticker", "fiscal_year", "metric", "value_raw", "source_file", "page"]].to_string(index=False))

    df["jump_flag"] = jump_labels(df)
    jumps = year_jumps(df)
    if len(jumps):
        print(f"⚠ {len(jumps)} year-over-year jumps > {JUMP_FACTOR:g}x (check the scale of both years):")
        print(jumps.to_string(index=False))
    else:
        print(f"Jump check: no metric changes more than {JUMP_FACTOR:g}x between consecutive years.")

    df.to_csv(FINAL, index=False)
    DB_PATH.unlink(missing_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        df.drop(columns=["final_check"]).to_sql("financials", con, index=False)
        load_metrics().drop(columns=["search_query"]).to_sql("metrics", con, index=False)
        con.execute("CREATE INDEX ix_fin ON financials(ticker, fiscal_year, metric)")
    print(f"Wrote {FINAL.name} ({len(df)} rows) and {DB_PATH.name} "
          f"(tables: financials, metrics)")

    s = stats(pd.read_csv(DRAFT))
    ACCURACY.write_text(json.dumps(s, indent=2))
    print_stats(s)
    print(f"Saved {ACCURACY.name}")


if __name__ == "__main__":
    main()
