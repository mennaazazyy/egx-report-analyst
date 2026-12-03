"""Phase 3 sanity check: a handful of questions with known answer pages, run through A and B.

    python scripts/try_search.py
    python scripts/try_search.py "your own question" --ticker COMI --year 2024

This is a smoke test, NOT the evaluation (Phase 7 does that properly with 50 questions).
A hit = a retrieved chunk whose page range covers a gold page of the gold file.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.retrieval.search import search  # noqa: E402

ORAS_ER = "data/raw/ORAS/2024_earnings_release.pdf"
QUESTIONS = [
    # (question, filters, gold file, gold pages) — gold pages checked by hand in the PDF
    ("What was Orascom Construction's revenue in FY 2024?", {"ticker": "ORAS", "year": 2024}, ORAS_ER, {1, 3}),
    ("What were Credit Agricole Egypt's total assets at 31 December 2023?",
     {"ticker": "CIEB", "year": 2023}, "data/raw/CIEB/2023_financial_statements.pdf", {6}),
    ("What does CIB's CEO say about the bank's new strategy?",
     {"ticker": "COMI", "year": 2024}, "data/raw/COMI/2024_annual_report.pdf", {31}),
    ("Which company reported adjusted EBITDA of USD 158.3 million?", {}, ORAS_ER, {1, 3}),
    ("How did the Egyptian pound devaluation affect Orascom's revenue?", {"ticker": "ORAS"}, ORAS_ER, {3}),
]


def is_hit(h: dict, gold_file: str, gold_pages: set[int]) -> bool:
    return h["source_file"] == gold_file and any(h["page_start"] <= p <= h["page_end"] for p in gold_pages)


def show(q: str, filters: dict, gold=None) -> tuple[int, int]:
    print(f"\nQ: {q}   filters={filters or 'none'}")
    found = {}
    for strategy in ("A", "B"):
        t = time.time()
        hits = search(q, strategy=strategy, **filters)
        dt = time.time() - t
        rank = next((i for i, h in enumerate(hits, 1) if gold and is_hit(h, *gold)), None)
        found[strategy] = rank
        tag = "" if not gold else (f"gold at rank {rank}" if rank else "gold NOT in top 5")
        print(f"  [{strategy}] {dt:.1f}s  {tag}")
        for i, h in enumerate(hits, 1):
            mark = "*" if gold and is_hit(h, *gold) else " "
            snippet = h["text"].replace("\n", " ")[:90]
            print(f"   {mark}{i}. {h['citation']:<55} {snippet}")
    return found.get("A"), found.get("B")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--ticker")
    ap.add_argument("--year", type=int)
    a = ap.parse_args()
    if a.question:
        show(a.question, {k: v for k, v in (("ticker", a.ticker), ("year", a.year)) if v})
        return
    results = [show(q, f, (gf, gp)) for q, f, gf, gp in QUESTIONS]
    for s, idx in (("A", 0), ("B", 1)):
        print(f"\n{s}: gold page in top 5 for {sum(r[idx] is not None for r in results)}/{len(results)} questions")


if __name__ == "__main__":
    main()
