"""Phase 4, step 3: human review of the LLM drafts, one row at a time. Resumable.

    python scripts/review_financials.py            # review drafted rows (opens a highlighted page image)
    python scripts/review_financials.py --no-open  # don't open images, just print the link
    python scripts/review_financials.py --missing  # second pass: rows where the LLM found nothing
    python scripts/review_financials.py --stats    # extraction accuracy so far
    python scripts/review_financials.py --claude-flags  # only rows Claude marked needs_human or wrong

Every answer is saved immediately to data/financials_review.csv, together with a snapshot of
what the LLM said, so accuracy is always measured against the LLM's ORIGINAL answer.

Reviewers: Menna (human) and Claude (data/claude_review.csv, reviewer=claude: page images checked).
Precedence: Claude < human answers < corrections, so a human answer always overrides Claude.
Claude's "needs_human" rows are pending: they count nowhere until a human decides them.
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
from src.financials.extract import (load_metrics, normalize_currency, normalize_scale, parse_number,  # noqa: E402
                                    value_in_millions)

DRAFT = ROOT / "data" / "financials_draft.csv"
PLAN = ROOT / "data" / "review_plan.csv"
REVIEW = ROOT / "data" / "financials_review.csv"
CORRECTIONS = ROOT / "data" / "review_corrections.csv"   # fixes to review answers; applied last
CLAUDE_REVIEW = ROOT / "data" / "claude_review.csv"       # Claude's verdicts; any human answer overrides
CLAUDE_FLAGS = ("needs_human", "wrong_value", "wrong_unit", "wrong_page", "not_reported")
CURRENCIES = {"EGP", "USD", "EUR", "%"}
IMG_DIR = DATA_PROCESSED / "review_pages"
FIELDS = ["row_id", "verdict", "value_raw", "currency", "scale", "source_file", "page", "note",
          "llm_value_raw", "llm_currency", "llm_scale", "llm_source_file", "llm_page", "auto_check",
          "review_group", "reviewed_at"]
HUMAN_GROUPS = ("failed_autocheck", "flagged_second_check", "random_sample")
STAT_GROUPS = HUMAN_GROUPS + ("auto_verified",)   # auto_verified was later reviewed by Claude, row by row
SHUFFLE_SEED = 7


# ----------------------------------------------------------------- helpers
def load_reviews(include_claude: bool = True) -> dict[str, dict]:
    """Every review answer, each tagged with its reviewer. Later sources override earlier ones:
    Claude's verdicts, then human answers (last answer per row wins), then corrections (they ALWAYS
    win, whatever their timestamp, so a late answer from an old session can't undo a correction)."""
    out = {}
    sources = ([(CLAUDE_REVIEW, "claude")] if include_claude else []) + [(REVIEW, "human"), (CORRECTIONS, "human")]
    for path, who in sources:
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                out.update({r["row_id"]: {**r, "reviewer": r.get("reviewer") or who} for r in csv.DictReader(fh)})
    return out


def decided(reviews: dict[str, dict]) -> dict[str, dict]:
    """Reviews with a final verdict (Claude's needs_human rows are still open)."""
    return {k: v for k, v in reviews.items() if v["verdict"] != "needs_human"}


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


def ask_valid(prompt: str, default: str, parse) -> str:
    """Ask until parse(answer) gives a valid value (input validation: a note typed into the
    currency prompt is rejected instead of being saved as the currency)."""
    while True:
        val = parse(ask(prompt, default))
        if val:
            return val
        print("    ✗ not a valid answer, try again")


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


def load_plan_into(df: pd.DataFrame) -> pd.DataFrame:
    if not PLAN.exists():
        sys.exit("No review plan yet -> run scripts/plan_review.py first")
    return df.merge(pd.read_csv(PLAN).drop(columns=["auto_check"]), on="row_id", how="left")


def review_drafts(df: pd.DataFrame, labels: dict, open_it: bool) -> None:
    df = load_plan_into(df)
    done = decided(load_reviews())
    todo_all = df[df["review_group"].isin(HUMAN_GROUPS)]
    # Shuffle the groups together (fixed seed) so a row's group can't be guessed from its position.
    todo_all = todo_all.sample(frac=1, random_state=SHUFFLE_SEED)
    rows = todo_all[~todo_all["row_id"].isin(done)]
    total = len(todo_all)
    print(f"Risk-based review: {total} rows ({', '.join(f'{g}: {(todo_all.review_group == g).sum()}' for g in HUMAN_GROUPS)}).")
    print(f"{total - len(rows)} already reviewed, {len(rows)} to go. Answers save instantly; [q] to stop any time.")
    for i, (_, r) in enumerate(rows.iterrows(), total - len(rows) + 1):
        if r["row_id"] in decided(load_reviews()):   # answered meanwhile (another session) -> don't ask twice
            continue
        llm = llm_snapshot(r)
        show_file, show_pg = r["llm_source_file"], int(r["llm_page"])
        card(i, total, r, labels[r["metric"]])
        print(f"  Number to check:  {r['llm_value_raw']}   {nz(r['llm_currency'])} {nz(r['llm_scale'])}")
        print(f"  Which means:      {meaning(r['llm_value'], nz(r['llm_currency']), nz(r['llm_scale']))}")
        print(f"  Quote:            \"{nz(r['llm_quote'])[:150]}\"")
        print(f"  Page:             {r['llm_doc_type'].replace('_', ' ')} p.{show_pg}   {page_url(show_file, show_pg)}")
        # Blinding: no "passed" verdicts are shown (avoids rubber-stamping = automation bias).
        # Only information that helps fix a suspected problem is shown.
        if r["review_group"] == "flagged_second_check":
            print(f"  Second opinion:   ⚠ Ultra model doubts the period/column: {nz(r['second_check_reason'])[:160]}")
            if nz(r["second_check_value"]):
                print(f"                    it sees {r['second_check_value']} as the FY{r['fiscal_year']} full-year value")
        elif r["auto_check"] == "ok":
            pass
        else:
            print(f"  Auto-check:       ✗ {r['auto_check']}")
            if nz(r.get("hint_page")):
                show_file, show_pg = r["hint_source_file"], int(r["hint_page"])
                print(f"                    → the number IS printed on {Path(show_file).stem} p.{show_pg} "
                      f"(image shows that page)   {page_url(show_file, show_pg)}")
        img = show_page(show_file, show_pg, r["llm_value_raw"], open_it)
        if not open_it:
            print(f"  Image:            {img}")
        if answer(r, llm, show_file, show_pg) == "quit":
            return
    print("\nReview list done. Optional next: --missing (rows the LLM didn't find), then --stats.")


def llm_snapshot(r: pd.Series) -> dict:
    return {"llm_value_raw": r["llm_value_raw"], "llm_currency": nz(r["llm_currency"]),
            "llm_scale": nz(r["llm_scale"]), "llm_source_file": r["llm_source_file"],
            "llm_page": int(r["llm_page"]), "auto_check": r["auto_check"], "review_group": r["review_group"]}


def answer(r: pd.Series, llm: dict, show_file: str, show_pg: int, suggestion: dict | None = None) -> str:
    """Ask for one verdict and save it. suggestion = Claude's proposed final answer ([a] accepts it).
    Returns 'saved', 'skip' or 'quit'."""
    keys = "  [y] LLM correct  [n] wrong  [p] right number, wrong page  [o] reopen page  [s] skip  [q] quit > "
    if suggestion:
        keys = "  [a] accept Claude's answer" + keys[1:]
    while True:
        k = input(keys).strip().lower()
        final = {"value_raw": r["llm_value_raw"], "currency": llm["llm_currency"], "scale": llm["llm_scale"],
                 "source_file": r["llm_source_file"], "page": llm["llm_page"]}
        if k == "o":
            show_page(show_file, show_pg, r["llm_value_raw"], True)
            continue
        if k == "q":
            return "quit"
        if k == "s":
            return "skip"
        if k == "a" and suggestion:
            final = dict(suggestion["final"])
            verdict = suggestion["verdict"]
        elif k == "y":
            verdict = "correct"
        elif k == "p":
            final["source_file"] = ask("source file", show_file)
            final["page"] = int(ask("page", str(show_pg)))
            verdict = classify(llm, final)
        elif k == "n":
            # Enter keeps the LLM's value (common case: value right, unit or page wrong).
            # 'x' must be typed on purpose: it records that the LLM reported a number the report doesn't state.
            v = ask("correct value exactly as printed (Enter = keep it; x = report doesn't state it)",
                    r["llm_value_raw"])
            if v.lower() == "x":
                verdict, final = "not_reported", {k2: "" for k2 in final}
            else:
                final["value_raw"] = v
                # short answers only: the normalizers match fragments ("colu-mn" -> millions),
                # so a sentence typed by mistake must be rejected before it reaches them
                final["currency"] = ask_valid(
                    "currency (EGP/USD/EUR/%)", final["currency"],
                    lambda s: normalize_currency(s) if len(s.split()) <= 2 and normalize_currency(s) in CURRENCIES else None)
                final["scale"] = ask_valid(
                    "scale (units/thousands/millions/billions/percent)", final["scale"],
                    lambda s: normalize_scale(s, final["currency"]) if len(s.split()) <= 3 else None)
                final["source_file"] = ask("source file", show_file)
                final["page"] = int(ask_valid("page", str(show_pg), lambda s: s if s.isdigit() else None))
                verdict = classify(llm, final)
        else:
            print("    ? type " + ("a, " if suggestion else "") + "y, n, p, o, s or q")
            continue
        note = ask("note (optional)") if k in ("n", "p") else ""
        if k == "a":
            note = "accepted Claude's answer"
        save_review({"row_id": r["row_id"], "verdict": verdict, **final, "note": note, **llm,
                     "reviewed_at": dt.datetime.now().isoformat(timespec="seconds")})
        print(f"    saved: {verdict}")
        return "saved"


def review_claude_flags(df: pd.DataFrame, labels: dict, open_it: bool) -> None:
    """Human check of Claude's review: only rows Claude marked needs_human or judged wrong.
    Not blinded on purpose: the job here is to confirm or overturn Claude's specific claim."""
    if not CLAUDE_REVIEW.exists():
        sys.exit(f"No {CLAUDE_REVIEW.name} yet")
    df = load_plan_into(df).set_index("row_id")
    claude = {r["row_id"]: r for r in csv.DictReader(CLAUDE_REVIEW.open(encoding="utf-8"))}
    flagged = [rid for rid, c in claude.items() if c["verdict"] in CLAUDE_FLAGS]
    # needs_human first (they block the table), then the wrong ones; stable order inside each
    flagged.sort(key=lambda rid: (claude[rid]["verdict"] != "needs_human", rid))
    human = load_reviews(include_claude=False)
    todo = [rid for rid in flagged if rid not in human]
    n_nh = sum(claude[rid]["verdict"] == "needs_human" for rid in flagged)
    print(f"Claude flagged {len(flagged)} rows ({n_nh} needs_human, {len(flagged) - n_nh} judged wrong). "
          f"{len(flagged) - len(todo)} already answered by you, {len(todo)} to go. [q] to stop any time.")
    for i, rid in enumerate(todo, len(flagged) - len(todo) + 1):
        if rid in load_reviews(include_claude=False):     # answered meanwhile in another session
            continue
        r, c = df.loc[rid].copy(), claude[rid]
        r["row_id"] = rid
        llm = llm_snapshot(r)
        card(i, len(flagged), r, labels[r["metric"]])
        print(f"  LLM said:         {r['llm_value_raw']}   {nz(r['llm_currency'])} {nz(r['llm_scale'])}"
              f"   = {meaning(r['llm_value'], nz(r['llm_currency']), nz(r['llm_scale']))}"
              f"   ({Path(r['llm_source_file']).stem} p.{int(r['llm_page'])})")
        print(f"  Claude's verdict: {c['verdict'].upper()}")
        print(f"  Claude's reason:  {c['reason']}")
        has_answer = c["verdict"] != "not_reported" and c["value_raw"]
        if has_answer and c["verdict"] == "needs_human":
            # an open question with no concrete change: nothing to "accept", decide with y / n
            fin = {k: c[k] for k in ("value_raw", "currency", "scale", "source_file", "page")}
            has_answer = classify(llm, fin) != "correct"
        if c["verdict"] == "needs_human" and not has_answer:
            print("  Claude's answer:  none: open question (see reason); decide with [y] or [n]")
        elif c["verdict"] == "not_reported":
            print("  Claude's answer:  the report does not state this metric (row stays empty)")
        elif has_answer:
            val = parse_number(c["value_raw"])
            print(f"  Claude's answer:  {c['value_raw']}   {c['currency']} {c['scale']}   = "
                  f"{meaning(val, c['currency'], c['scale'])}   ({Path(c['source_file']).stem} p.{c['page']})")
        show_file = c["source_file"] or r["llm_source_file"]
        show_pg = int(float(c["page"])) if c["page"] else int(r["llm_page"])
        print(f"  Page:             {page_url(show_file, show_pg)}")
        img = show_page(show_file, show_pg, c["value_raw"] or r["llm_value_raw"], open_it)
        if not open_it:
            print(f"  Image:            {img}")
        suggestion = None
        if c["verdict"] == "not_reported" or has_answer:
            final = {k: c[k] for k in ("value_raw", "currency", "scale", "source_file", "page")}
            verdict = "not_reported" if c["verdict"] == "not_reported" else classify(llm, final)
            if verdict != "not_reported":
                final["page"] = int(float(final["page"]))
            suggestion = {"final": final, "verdict": verdict}
        if answer(r, llm, show_file, show_pg, suggestion) == "quit":
            return
    print("\nAll Claude flags answered. Next: python scripts/build_financials_db.py")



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
                         "review_group": "not_found", "reviewed_at": dt.datetime.now().isoformat(timespec="seconds")})
        elif k == "v":
            cur = normalize_currency(ask("currency (EGP/USD/%)")) or ""
            save_review({"row_id": r["row_id"], "verdict": "found_by_human", "value_raw": ask("value exactly as printed"),
                         "currency": cur, "scale": normalize_scale(ask("scale (thousands/millions/billions/percent)"), cur) or "",
                         "source_file": ask("source file (e.g. data/raw/COMI/2024_annual_report.pdf)"),
                         "page": int(ask("page")), "note": ask("note (optional)"), "auto_check": "not_found",
                         "review_group": "not_found", "reviewed_at": dt.datetime.now().isoformat(timespec="seconds")})


# ----------------------------------------------------------------- accuracy
def stats(df: pd.DataFrame) -> dict:
    all_rev = load_reviews()
    rev = pd.DataFrame(decided(all_rev).values())     # needs_human rows: pending, counted nowhere
    drafted = int((df["auto_check"] != "not_found").sum())
    out = {"targets": len(df), "drafted_by_llm": drafted, "coverage": round(drafted / len(df), 3)}
    plan = pd.read_csv(PLAN) if PLAN.exists() else None
    if plan is None:
        return out
    group_of = dict(zip(plan["row_id"], plan["review_group"]))
    sizes = plan["review_group"].value_counts().to_dict()
    out["group_sizes"] = sizes
    if rev.empty:
        return out
    rev["group"] = rev["row_id"].map(group_of)

    per_group = {}
    for g in STAT_GROUPS:
        d = rev[rev["group"] == g]
        n = len(d)
        vc = d["verdict"].value_counts().to_dict()
        full = vc.get("correct", 0)
        value_unit = full + vc.get("wrong_page", 0)            # number and unit right, page may be off
        per_group[g] = {"size": sizes.get(g, 0), "reviewed": n, "verdicts": vc,
                        "by_reviewer": d["reviewer"].value_counts().to_dict(),
                        "pending_needs_human": sum(v["verdict"] == "needs_human" and group_of.get(k) == g
                                                   for k, v in all_rev.items()),
                        "fully_correct": full, "accuracy_fully_correct": round(full / n, 3) if n else None,
                        "accuracy_value_and_unit": round(value_unit / n, 3) if n else None}
        if g in ("random_sample", "auto_verified") and n:
            lo, hi = wilson(full, n)
            per_group[g]["ci95_fully_correct"] = [round(lo, 3), round(hi, 3)]
    out["per_group"] = per_group

    # auto-verified group: accuracy ESTIMATED from the random sample (same population, picked at random)
    rs, n_auto = per_group["random_sample"], sizes.get("auto_verified", 0)
    if rs["reviewed"]:
        p = rs["fully_correct"] / rs["reviewed"]
        lo, hi = rs["ci95_fully_correct"]
        out["auto_verified_estimate"] = {
            "size": n_auto, "estimated_accuracy": round(p, 3), "ci95": [lo, hi],
            "expected_errors": round((1 - p) * n_auto, 1),
            "expected_errors_ci95": [round((1 - hi) * n_auto, 1), round((1 - lo) * n_auto, 1)]}
        av = per_group["auto_verified"]
        if av["reviewed"]:   # the group was later reviewed row by row: check the estimate against reality
            out["auto_verified_estimate"]["measured_accuracy"] = av["accuracy_fully_correct"]
            out["auto_verified_estimate"]["measured_on"] = av["reviewed"]
            out["auto_verified_estimate"]["measured_inside_ci95"] = bool(lo <= av["accuracy_fully_correct"] <= hi)

    # second check (Ultra): when it raised a flag, was there really an error? (its precision)
    fl = per_group["flagged_second_check"]
    if fl["reviewed"]:
        out["second_check"] = {"flagged": fl["size"], "reviewed": fl["reviewed"],
                               "flag_was_right": fl["reviewed"] - fl["fully_correct"],
                               "precision": round(1 - fl["fully_correct"] / fl["reviewed"], 3),
                               "errors_missed_in_sample": rs["reviewed"] - rs["fully_correct"]}

    # LLM accuracy over ALL drafts, estimated by strata: two groups fully reviewed (exact),
    # passed+agreed (sample + auto) estimated from the sample. Only valid once every group is complete.
    complete = all(per_group[g]["reviewed"] == per_group[g]["size"] for g in HUMAN_GROUPS)
    # Once auto_verified is reviewed too, every draft has a verdict: accuracy is MEASURED, not estimated.
    drafts = rev[rev["group"].isin(STAT_GROUPS)]
    if len(drafts):
        ok = int((drafts["verdict"] == "correct").sum())
        lo_m, hi_m = wilson(ok, len(drafts))
        out["llm_accuracy_all_drafts_measured"] = {
            "correct": ok, "decided": len(drafts), "of_drafts": drafted, "accuracy": round(ok / len(drafts), 3),
            "ci95": [round(lo_m, 3), round(hi_m, 3)],
            "pending_needs_human": drafted - len(drafts),
            "note": "every drafted row checked against its page (human or Claude); needs_human rows excluded"}
    if complete and rs["reviewed"]:
        n_pa = rs["size"] + n_auto
        exact = per_group["failed_autocheck"]["fully_correct"] + fl["fully_correct"]
        lo, hi = rs["ci95_fully_correct"]
        out["llm_accuracy_all_drafts_estimate"] = {
            "estimate": round((exact + p * n_pa) / drafted, 3),
            "ci95": [round((exact + lo * n_pa) / drafted, 3), round((exact + hi * n_pa) / drafted, 3)],
            "method": "stratified: failed + flagged groups exact (fully reviewed); passed+agreed group "
                      "estimated from its random sample"}

    # Reviewer split + how often a human upheld Claude's "wrong" calls (Claude's flag precision)
    out["by_reviewer"] = rev[rev["group"].isin(STAT_GROUPS)]["reviewer"].value_counts().to_dict()
    if CLAUDE_REVIEW.exists():
        claude = {r["row_id"]: r for r in csv.DictReader(CLAUDE_REVIEW.open(encoding="utf-8"))}
        human = load_reviews(include_claude=False)
        wrong = [k for k, c in claude.items() if c["verdict"] in CLAUDE_FLAGS and c["verdict"] != "needs_human"]
        checked = [k for k in wrong if k in human]
        upheld = sum(human[k]["verdict"] == claude[k]["verdict"] for k in checked)
        out["claude_review"] = {
            "rows": len(claude), "verdicts": pd.Series([c["verdict"] for c in claude.values()]).value_counts().to_dict(),
            "wrong_calls": len(wrong), "wrong_calls_checked_by_human": len(checked),
            "human_agreed_same_verdict": upheld,
            "pending_needs_human": sum(v["verdict"] == "needs_human" for v in all_rev.values())}

    m = rev[rev["group"] == "not_found"]["verdict"].value_counts().to_dict()
    if m:
        out["missing_pass"] = m
    return out


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. Unlike p ± 1.96·sqrt(p(1-p)/n), it stays sensible
    for small n and for p near 0 or 1 (30/30 correct does NOT mean 'certainly 100%')."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def print_stats(s: dict) -> None:
    print(f"\nTargets: {s['targets']} | LLM drafted: {s['drafted_by_llm']} ({s['coverage']:.0%} coverage)")
    if "group_sizes" in s:
        print("Groups:", s["group_sizes"])
    if "per_group" not in s:
        print("No reviews yet.")
        return
    for g, d in s["per_group"].items():
        if not d["reviewed"]:
            print(f"  {g:<22} 0/{d['size']} reviewed")
            continue
        line = (f"  {g:<22} {d['reviewed']}/{d['size']} reviewed | fully correct {d['fully_correct']}/{d['reviewed']}"
                f" = {d['accuracy_fully_correct']:.1%} | value+unit {d['accuracy_value_and_unit']:.1%}")
        if "ci95_fully_correct" in d:
            lo, hi = d["ci95_fully_correct"]
            line += f" | 95% CI {lo:.1%}–{hi:.1%}"
        print(line + f"   {d['verdicts']}   reviewers {d['by_reviewer']}"
              + (f"   +{d['pending_needs_human']} pending" if d["pending_needs_human"] else ""))
    if "auto_verified_estimate" in s:
        a = s["auto_verified_estimate"]
        print(f"  auto_verified estimate from the sample: {a['estimated_accuracy']:.1%} "
              f"(95% CI {a['ci95'][0]:.1%}–{a['ci95'][1]:.1%}) -> expected errors {a['expected_errors']} "
              f"(range {a['expected_errors_ci95'][0]}–{a['expected_errors_ci95'][1]})"
              + (f" | measured {a['measured_accuracy']:.1%} on {a['measured_on']} rows "
                 f"({'inside' if a['measured_inside_ci95'] else 'OUTSIDE'} the CI)" if "measured_accuracy" in a else ""))
    if "second_check" in s:
        c = s["second_check"]
        print(f"  second check (Ultra): flags right {c['flag_was_right']}/{c['reviewed']} = {c['precision']:.1%} precision; "
              f"errors it missed in the random sample: {c['errors_missed_in_sample']}")
    if "llm_accuracy_all_drafts_estimate" in s:
        e = s["llm_accuracy_all_drafts_estimate"]
        print(f"  LLM accuracy, all {s['drafted_by_llm']} drafts (stratified estimate): {e['estimate']:.1%} "
              f"(95% CI {e['ci95'][0]:.1%}–{e['ci95'][1]:.1%})")
    if "llm_accuracy_all_drafts_measured" in s:
        m = s["llm_accuracy_all_drafts_measured"]
        print(f"  LLM accuracy, MEASURED: {m['correct']}/{m['decided']} = {m['accuracy']:.1%} "
              f"(95% CI {m['ci95'][0]:.1%}–{m['ci95'][1]:.1%}); {m['pending_needs_human']} drafts pending")
    if "claude_review" in s:
        c = s["claude_review"]
        print(f"  Claude review: {c['rows']} rows {c['verdicts']} | pending needs_human: {c['pending_needs_human']} | "
              f"your check of Claude's 'wrong' calls: {c['human_agreed_same_verdict']}/{c['wrong_calls_checked_by_human']} "
              f"same verdict ({c['wrong_calls']} wrong calls in total)")
    if "missing_pass" in s:
        print(f"  missing-values pass: {s['missing_pass']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--missing", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--claude-flags", action="store_true", help="only rows Claude marked needs_human or wrong")
    a = ap.parse_args()
    df = pd.read_csv(DRAFT)
    labels = load_metrics().set_index("metric")["label"].to_dict()
    if a.stats:
        print_stats(stats(df))
    elif a.claude_flags:
        review_claude_flags(df, labels, open_it=not a.no_open)
        print_stats(stats(df))
    elif a.missing:
        review_missing(df, labels)
    else:
        review_drafts(df, labels, open_it=not a.no_open)
        print_stats(stats(df))


if __name__ == "__main__":
    main()
