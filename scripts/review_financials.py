"""Phase 4, step 3: human review of the LLM drafts, one row at a time. Resumable.

    python scripts/review_financials.py            # review drafted rows (opens a highlighted page image)
    python scripts/review_financials.py --no-open  # don't open images, just print the link
    python scripts/review_financials.py --missing  # second pass: rows where the LLM found nothing
    python scripts/review_financials.py --stats    # extraction accuracy so far

Every answer is saved immediately to data/financials_review.csv, together with a snapshot of
what the LLM said, so accuracy is always measured against the LLM's ORIGINAL answer.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd
import pymupdf

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED, ROOT  # noqa: E402
from src.financials.extract import load_metrics, normalize_currency, normalize_scale, value_in_millions  # noqa: E402

DRAFT = ROOT / "data" / "financials_draft.csv"
REVIEW = ROOT / "data" / "financials_review.csv"
IMG_DIR = DATA_PROCESSED / "review_pages"
FIELDS = ["row_id", "verdict", "value_raw", "currency", "scale", "source_file", "page", "note",
          "llm_value_raw", "llm_currency", "llm_scale", "llm_source_file", "llm_page", "auto_check", "reviewed_at"]
FIELD_ERRORS = ("wrong_value", "wrong_unit", "wrong_page")


# ----------------------------------------------------------------- helpers
def load_reviews() -> dict[str, dict]:
    if not REVIEW.exists():
        return {}
    with REVIEW.open(encoding="utf-8") as fh:
        return {r["row_id"]: r for r in csv.DictReader(fh)}   # last answer per row wins


def save_review(row: dict) -> None:
    new = not REVIEW.exists()
    with REVIEW.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def nz(v) -> str:
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def meaning(value, currency: str, scale: str) -> str:
    """Plain-language size of the number, so a wrong scale (a 1000x error) is obvious at a glance."""
    if scale == "percent":
        return f"{value}%"
    mn = value_in_millions(value if pd.notna(value) else None, scale or None)
    if mn is None:
        return "⚠ scale unknown: check the table header or caption (units? thousands? millions?)"
    if abs(mn) >= 1000:
        return f"{currency} {mn / 1000:,.1f} billion"
    return f"{currency} {mn:,.1f} million"


def page_url(source_file: str, page) -> str:
    return f"file://{ROOT / source_file}#page={int(float(page))}"


def show_page(source_file: str, page, value_raw: str, open_it: bool) -> Path:
    """Render the page to PNG with every occurrence of the number highlighted; open it."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(ROOT / source_file))          # fresh copy: annotations stay in memory only
    p = doc[int(float(page)) - 1]
    needle = re.sub(r"[()%]", "", value_raw or "").strip()
    for rect in (p.search_for(needle) if needle else []):
        p.add_highlight_annot(rect)
        p.draw_rect(rect + (-2, -2, 2, 2), color=(1, 0, 0), width=1.2)
    out = IMG_DIR / f"{Path(source_file).parent.name}_{Path(source_file).stem}_p{int(float(page))}.png"
    p.get_pixmap(dpi=110, annots=True).save(out)
    if open_it:
        subprocess.run(["open", str(out)], check=False)
    return out


def ask(prompt: str, default: str = "") -> str:
    ans = input(f"    {prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    return ans or default


def classify(llm: dict, final: dict) -> str:
    """Which part of the LLM's answer was wrong (first match wins: value > unit > page)."""
    def num(s):
        return re.sub(r"[^\d.\-]", "", str(s).replace("(", "-"))
    if num(final["value_raw"]) != num(llm["llm_value_raw"]):
        return "wrong_value"
    if (final["currency"], final["scale"]) != (llm["llm_currency"], llm["llm_scale"]):
        return "wrong_unit"
    if (final["source_file"], str(int(float(final["page"])))) != (llm["llm_source_file"], str(int(float(llm["llm_page"])))):
        return "wrong_page"
    return "correct"


# ----------------------------------------------------------------- review loops
def card(i: int, n: int, r: pd.Series, label: str) -> None:
    print("\n" + "─" * 100)
    print(f"[{i}/{n}]  {r['company']} ({r['ticker']}) · FY{r['fiscal_year']} · {label}"
          + ("" if r["source_note"] == "own report" else f"   ⚠ {r['source_note']}"))


def review_drafts(df: pd.DataFrame, labels: dict, open_it: bool) -> None:
    done = load_reviews()
    rows = df[(df["auto_check"] != "not_found") & (~df["row_id"].isin(done))]
    total = (df["auto_check"] != "not_found").sum()
    print(f"{total - len(rows)}/{total} drafted rows already reviewed, {len(rows)} to go. "
          f"Answers save instantly; [q] to stop any time.")
    for i, (_, r) in enumerate(rows.iterrows(), total - len(rows) + 1):
        llm = {"llm_value_raw": r["llm_value_raw"], "llm_currency": nz(r["llm_currency"]),
               "llm_scale": nz(r["llm_scale"]), "llm_source_file": r["llm_source_file"],
               "llm_page": int(r["llm_page"]), "auto_check": r["auto_check"]}
        show_file, show_pg = r["llm_source_file"], int(r["llm_page"])
        card(i, total, r, labels[r["metric"]])
        print(f"  Number to check:  {r['llm_value_raw']}   {nz(r['llm_currency'])} {nz(r['llm_scale'])}")
        print(f"  Which means:      {meaning(r['llm_value'], nz(r['llm_currency']), nz(r['llm_scale']))}")
        print(f"  Quote:            \"{nz(r['llm_quote'])[:150]}\"")
        print(f"  Page:             {r['llm_doc_type'].replace('_', ' ')} p.{show_pg}   {page_url(show_file, show_pg)}")
        if r["auto_check"] == "ok":
            print("  Auto-check:       ✓ number is printed on this page")
        else:
            print(f"  Auto-check:       ✗ {r['auto_check']}")
            if nz(r.get("hint_page")):
                show_file, show_pg = r["hint_source_file"], int(r["hint_page"])
                print(f"                    → the number IS printed on {Path(show_file).stem} p.{show_pg} "
                      f"(image shows that page)   {page_url(show_file, show_pg)}")
        img = show_page(show_file, show_pg, r["llm_value_raw"], open_it)
        if not open_it:
            print(f"  Image:            {img}")

        while True:
            k = input("  [y] correct  [n] wrong  [p] right number, wrong page  [o] reopen page  [s] skip  [q] quit > ").strip().lower()
            final = {"value_raw": r["llm_value_raw"], "currency": llm["llm_currency"], "scale": llm["llm_scale"],
                     "source_file": r["llm_source_file"], "page": llm["llm_page"]}
            if k == "o":
                show_page(show_file, show_pg, r["llm_value_raw"], True)
                continue
            if k == "q":
                return
            if k == "s":
                break
            if k == "y":
                verdict = "correct"
            elif k == "p":
                final["source_file"] = ask("source file", show_file)
                final["page"] = int(ask("page", str(show_pg)))
                verdict = classify(llm, final)
            elif k == "n":
                v = ask("correct value exactly as printed, or x if the report doesn't state it", "x")
                if v.lower() == "x":
                    verdict, final = "not_reported", {k2: "" for k2 in final}
                else:
                    final["value_raw"] = v
                    final["currency"] = normalize_currency(ask("currency (EGP/USD/%)", final["currency"])) or ""
                    final["scale"] = normalize_scale(ask("scale (thousands/millions/billions/percent)", final["scale"]),
                                                     final["currency"]) or ""
                    final["source_file"] = ask("source file", show_file)
                    final["page"] = int(ask("page", str(show_pg)))
                    verdict = classify(llm, final)
            else:
                print("    ? type y, n, p, o, s or q")
                continue
            note = ask("note (optional)") if k in ("n", "p") else ""
            save_review({"row_id": r["row_id"], "verdict": verdict, **final, "note": note, **llm,
                         "reviewed_at": dt.datetime.now().isoformat(timespec="seconds")})
            print(f"    saved: {verdict}")
            break
    print("\nAll drafted rows reviewed. Optional next: --missing (rows the LLM didn't find), then --stats.")


def review_missing(df: pd.DataFrame, labels: dict) -> None:
    done = load_reviews()
    rows = df[(df["auto_check"] == "not_found") & (~df["row_id"].isin(done))]
    print(f"{len(rows)} rows where the LLM found nothing. Fill any you can find quickly; [x] leaves it empty.")
    for i, (_, r) in enumerate(rows.iterrows(), 1):
        card(i, len(rows), r, labels[r["metric"]])
        k = input("  [v] enter a value  [x] leave empty  [s] skip  [q] quit > ").strip().lower()
        if k == "q":
            return
        if k == "x":
            save_review({"row_id": r["row_id"], "verdict": "left_empty", "auto_check": "not_found",
                         "reviewed_at": dt.datetime.now().isoformat(timespec="seconds")})
        elif k == "v":
            cur = normalize_currency(ask("currency (EGP/USD/%)")) or ""
            save_review({"row_id": r["row_id"], "verdict": "found_by_human", "value_raw": ask("value exactly as printed"),
                         "currency": cur, "scale": normalize_scale(ask("scale (thousands/millions/billions/percent)"), cur) or "",
                         "source_file": ask("source file (e.g. data/raw/COMI/2024_annual_report.pdf)"),
                         "page": int(ask("page")), "note": ask("note (optional)"), "auto_check": "not_found",
                         "reviewed_at": dt.datetime.now().isoformat(timespec="seconds")})


# ----------------------------------------------------------------- accuracy
def stats(df: pd.DataFrame) -> dict:
    rev = pd.DataFrame(load_reviews().values())
    drafted = int((df["auto_check"] != "not_found").sum())
    out = {"targets": len(df), "drafted_by_llm": drafted, "coverage": round(drafted / len(df), 3)}
    if rev.empty:
        return out
    d = rev[rev["auto_check"] != "not_found"]          # reviewed LLM drafts
    n = len(d)
    vc = d["verdict"].value_counts().to_dict()
    value_ok = vc.get("correct", 0) + vc.get("wrong_page", 0)
    out.update({
        "reviewed_drafts": n,
        "verdicts": vc,
        "fully_correct": vc.get("correct", 0),
        "accuracy_fully_correct": round(vc.get("correct", 0) / n, 3) if n else None,   # value + unit + page
        "accuracy_value_and_unit": round(value_ok / n, 3) if n else None,               # page may be off
    })
    if n:   # was the automatic checker a good alarm?
        ok = d[d["auto_check"] == "ok"]
        flagged = d[d["auto_check"] != "ok"]
        out["auto_check"] = {
            "passed": len(ok), "passed_and_correct": int((ok["verdict"] == "correct").sum()),
            "flagged": len(flagged), "flagged_and_wrong": int((flagged["verdict"] != "correct").sum()),
        }
    m = rev[rev["auto_check"] == "not_found"]["verdict"].value_counts().to_dict()
    if m:
        out["missing_pass"] = m
    return out


def print_stats(s: dict) -> None:
    print(f"\nTargets: {s['targets']} | LLM drafted: {s['drafted_by_llm']} ({s['coverage']:.0%} coverage)")
    if "reviewed_drafts" not in s:
        print("No reviews yet.")
        return
    n = s["reviewed_drafts"]
    print(f"Reviewed drafts: {n}   verdicts: {s['verdicts']}")
    print(f"  fully correct (value + unit + page): {s['fully_correct']}/{n} = {s['accuracy_fully_correct']:.1%}")
    print(f"  value + unit correct (page may differ): {s['accuracy_value_and_unit']:.1%}")
    a = s["auto_check"]
    print(f"  auto-check passed {a['passed']}: {a['passed_and_correct']} truly correct | "
          f"flagged {a['flagged']}: {a['flagged_and_wrong']} truly had an error")
    if "missing_pass" in s:
        print(f"  missing-values pass: {s['missing_pass']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--missing", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(DRAFT)
    labels = load_metrics().set_index("metric")["label"].to_dict()
    if a.stats:
        print_stats(stats(df))
    elif a.missing:
        review_missing(df, labels)
    else:
        review_drafts(df, labels, open_it=not a.no_open)
        print_stats(stats(df))


if __name__ == "__main__":
    main()
