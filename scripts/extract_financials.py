"""Phase 4, step 2: LLM-draft the key numbers -> data/financials_draft.csv (to be human-reviewed).

    python scripts/extract_financials.py                 # all companies/years (resumable)
    python scripts/extract_financials.py --only ORAS     # one company (testing)

Raw retrieval + LLM answers are cached per company-year in data/processed/extract/, so a re-run
only calls the APIs for what's missing. Delete a cache file to redo that company-year.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED, ROOT  # noqa: E402
from src.financials.extract import ask_llm, gather_chunks, targets, to_rows  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from build_chunks import COMPANIES  # noqa: E402

CACHE = DATA_PROCESSED / "extract"
DRAFT = ROOT / "data" / "financials_draft.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="ticker to run (testing)")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    todo = [t for t in targets() if not args.only or t["ticker"] == args.only]
    print(f"{len(todo)} company-years, {sum(len(t['metrics']) for t in todo)} values to extract")
    rows, t0 = [], time.time()
    for i, t in enumerate(todo, 1):
        company = COMPANIES[t["ticker"]]
        cache = CACHE / f"{t['ticker']}_{t['fiscal_year']}.json"
        if cache.exists():
            saved = json.loads(cache.read_text())
            chunks, answer = saved["chunks"], saved["answer"]
        else:
            chunks = gather_chunks(t)
            answer = ask_llm(t, company, chunks)
            cache.write_text(json.dumps({"target": t, "chunks": chunks, "answer": answer}, ensure_ascii=False))
        new = to_rows(t, company, chunks, answer)
        rows += new
        found = sum(r["auto_check"] != "not_found" for r in new)
        ok = sum(r["auto_check"] == "ok" for r in new)
        print(f"  [{i}/{len(todo)}] {t['ticker']} FY{t['fiscal_year']}: {found}/{len(new)} found, "
              f"{ok} pass auto-check  ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    if args.only and DRAFT.exists():      # keep other companies' rows
        old = pd.read_csv(DRAFT)
        df = pd.concat([old[old["ticker"] != args.only], df], ignore_index=True)
    df = df.sort_values(["ticker", "fiscal_year", "metric"]).reset_index(drop=True)
    df.to_csv(DRAFT, index=False)

    found = df[df["auto_check"] != "not_found"]
    print(f"\nWrote {DRAFT.relative_to(ROOT)}: {len(df)} targets, {len(found)} drafted "
          f"({len(found) / len(df):.0%} coverage), {(found['auto_check'] == 'ok').sum()} pass all auto-checks")
    print("Auto-check issues:", found.loc[found["auto_check"] != "ok", "auto_check"].value_counts().to_dict())


if __name__ == "__main__":
    main()
