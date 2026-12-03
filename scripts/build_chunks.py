"""Phase 2: parse every usable PDF in the manifest and write both chunk sets.

    python scripts/build_chunks.py            # reuse data/processed/pages.jsonl if it exists
    python scripts/build_chunks.py --reparse  # parse the PDFs again (~a few minutes)

Outputs (data/processed/):
    pages.jsonl     one line per page: metadata + ordered elements (heading/text/table)
    chunks_A.jsonl  fixed-size chunks
    chunks_B.jsonl  structure-aware chunks
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED, MANIFEST, ROOT  # noqa: E402
from src.ingest.chunk import chunk_fixed, chunk_structure  # noqa: E402
from src.ingest.parse import drop_boilerplate  # noqa: E402

COMPANIES = {
    "COMI": "Commercial International Bank (CIB)",
    "HRHO": "EFG Holding",
    "ORAS": "Orascom Construction",
    "MASR": "Madinet Masr",
    "GBCO": "GB Corp",
    "FAIT": "Faisal Islamic Bank of Egypt",
    "EFIH": "e-finance",
    "ETEL": "Telecom Egypt",
    "ISPH": "Ibnsina Pharma",
    "TMGH": "Talaat Moustafa Group",
    "CIEB": "Credit Agricole Egypt",
}
META_COLS = ["company", "ticker", "sector", "year", "doc_type", "source_file"]


def _parse_one(row: dict) -> list[dict]:
    warnings.filterwarnings("ignore")
    from src.ingest.parse import parse_pdf
    pages = parse_pdf(str(ROOT / row["file"]))
    meta = {
        "company": COMPANIES[row["ticker"]], "ticker": row["ticker"], "sector": row["sector"],
        "year": int(row["year"]), "doc_type": row["doc_type"], "source_file": row["file"],
    }
    return [{**meta, **p} for p in pages]


def parse_all(manifest: pd.DataFrame) -> list[dict]:
    rows = manifest.to_dict("records")
    out = []
    with ProcessPoolExecutor() as ex:
        futures = {ex.submit(_parse_one, r): r["file"] for r in rows}
        for i, f in enumerate(as_completed(futures), 1):
            pages = f.result()
            out += pages
            print(f"  [{i}/{len(rows)}] {futures[f]}: {len(pages)} pages", flush=True)
    out.sort(key=lambda p: (p["source_file"], p["page"]))
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def build_chunks(pages: list[dict], strategy: str) -> list[dict]:
    fn = chunk_fixed if strategy == "A" else chunk_structure
    by_doc: dict[str, list[dict]] = {}
    for p in pages:
        by_doc.setdefault(p["source_file"], []).append(p)

    out = []
    for src, doc_pages in by_doc.items():
        meta = {k: doc_pages[0][k] for k in META_COLS}
        stem = f"{meta['ticker']}_{meta['year']}_{meta['doc_type']}"
        for i, c in enumerate(fn(doc_pages)):
            out.append({"chunk_id": f"{stem}_{strategy}_{i:04d}", "strategy": strategy, **meta, **c})
    return out


def report(name: str, chunks: list[dict]) -> None:
    toks = [c["n_tokens"] for c in chunks]
    print(f"\n{name}: {len(chunks):,} chunks | tokens median {statistics.median(toks):.0f}, "
          f"min {min(toks)}, max {max(toks)}, total {sum(toks):,}")
    print("  content types:", dict(Counter(c["content_type"] for c in chunks)))
    print("  multi-page chunks:", sum(c["page_start"] != c["page_end"] for c in chunks))
    print("  chunks per company:", dict(sorted(Counter(c["ticker"] for c in chunks).items())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reparse", action="store_true", help="parse PDFs even if pages.jsonl exists")
    args = ap.parse_args()

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    pages_path = DATA_PROCESSED / "pages.jsonl"

    manifest = pd.read_csv(MANIFEST)
    usable = manifest[manifest["status"].str.startswith("OK")]
    print(f"Manifest: {len(manifest)} files, {len(usable)} usable "
          f"(skipped: {', '.join(manifest.loc[~manifest.index.isin(usable.index), 'file'])})")

    if pages_path.exists() and not args.reparse:
        pages = read_jsonl(pages_path)
        print(f"Loaded {len(pages):,} parsed pages from {pages_path.name} (use --reparse to redo)")
    else:
        print("Parsing PDFs...")
        pages = parse_all(usable)
        write_jsonl(pages_path, pages)
        total = int(usable["pages"].sum())
        print(f"Kept {len(pages):,} of {total:,} pages ({total - len(pages)} had no usable text)")

    pages = drop_boilerplate(pages)   # also applied to an older cache
    pages = [p for p in pages if p["elements"]]
    n_tables = sum(e["type"] == "table" for p in pages for e in p["elements"])
    print(f"Tables found: {n_tables:,}")

    for strategy in ("A", "B"):
        chunks = build_chunks(pages, strategy)
        write_jsonl(DATA_PROCESSED / f"chunks_{strategy}.jsonl", chunks)
        report(f"chunks_{strategy}.jsonl", chunks)


if __name__ == "__main__":
    main()
