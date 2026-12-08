"""The agent's three tools. Each returns Evidence items with one shape (see state.py), so the answer
step and the number verifier treat a table row, a report chunk and a calculation the same way.

  query_financials(sql)   read-only SQL on data/financials.db (the reviewed key-numbers table)
  search_reports(query)   Phase 3 hybrid search (BM25 + vectors -> RRF -> rerank), chunking B
  calculate(expression)   safe arithmetic: parsed into a syntax tree, only numbers and + - * / allowed
"""
from __future__ import annotations

import ast
import operator as op
import re

from src.financials import db
from src.financials.extract import parse_number
from src.retrieval.search import search

SCALE_WORD = {"units": "", "thousands": " thousand", "millions": " million", "billions": " billion", "percent": "%"}

# ---------------------------------------------------------------- query_financials
TABLE_SCHEMA = """Table financials (one row per company x fiscal year x metric; every row was checked against the PDF page):
  ticker TEXT, company TEXT, sector TEXT, fiscal_year INTEGER (2023-2025), metric TEXT,
  value REAL (number exactly as printed in the report), value_raw TEXT, currency TEXT ('EGP', 'USD' or '%'),
  scale TEXT ('units','thousands','millions','billions','percent'),
  value_mn REAL (value converted to millions of the currency; NULL for percentages; USE THIS to compare companies),
  source_file TEXT, page INTEGER, verification TEXT
Table metrics: metric TEXT, label TEXT, applies_to TEXT, unit_type TEXT, definition TEXT
Metrics: revenue, net_profit (attributable to shareholders), total_assets, total_equity (incl. minority interest),
  roe, npl_ratio, car (banks), ebitda, contracted_sales (real estate), backlog (construction).
A missing row means the value is not in the table (not reported, or not extracted) - it does NOT mean zero."""

COLUMNS = "ticker, company, fiscal_year, metric, value, value_raw, currency, scale, value_mn, source_file, page, verification"


def _row_evidence(r: dict) -> dict:
    scale = r.get("scale") or ""
    unit = "%" if scale == "percent" else f"{r.get('currency', '')}{SCALE_WORD.get(scale, '')}"
    mn = f" (= {r['value_mn']:,.1f} {r['currency']} million)" if r.get("value_mn") is not None and scale != "millions" else ""
    text = (f"{r.get('company', r.get('ticker'))} ({r.get('ticker')}) FY{r.get('fiscal_year')} {r.get('metric')}: "
            f"{r.get('value_raw')} {unit}{mn} [key-numbers table, checked by {r.get('verification', '?')}]")
    nums = [{"value": parse_number(r.get("value_raw")), "scale": scale}]
    if r.get("value_mn") is not None:
        nums.append({"value": r["value_mn"], "scale": "millions"})
    return {"kind": "table", "text": text, "source_file": r.get("source_file", ""), "page": r.get("page"),
            "citation": f"{r.get('source_file', '').split('raw/')[-1]} p.{r.get('page')}", "numbers": nums}


def query_financials(sql: str) -> list[dict]:
    """Run the LLM's SQL through db.query (read-only connection + single SELECT only). Only rows that
    carry a value and a source can become evidence; other columns (e.g. a COUNT) are shown as-is."""
    rows = db.query(sql)
    out = []
    for r in rows:
        if {"value_raw", "source_file", "page"} <= r.keys():
            out.append(_row_evidence(r))
        else:   # aggregate / custom select: still evidence, but has no page to cite
            out.append({"kind": "table", "text": "SQL result: " + ", ".join(f"{k}={v}" for k, v in r.items()),
                        "citation": "key-numbers table (computed by SQL)", "source_file": "", "page": None,
                        "numbers": [{"value": v, "scale": ""} for v in r.values() if isinstance(v, (int, float))]})
    return out


def lookup_financials(tickers: list[str], metrics: list[str], years: list[int]) -> list[dict]:
    """Fallback when the LLM's SQL fails: the same question as a fixed, parameter-free query built in code."""
    def lst(xs, quote):
        return ",".join((f"'{x}'" if quote else str(int(x))) for x in xs if re.fullmatch(r"[A-Za-z_0-9]+", str(x)))
    where = []
    if tickers:
        where.append(f"ticker IN ({lst(tickers, True)})")
    if metrics:
        where.append(f"metric IN ({lst(metrics, True)})")
    if years:
        where.append(f"fiscal_year IN ({lst(years, False)})")
    if not where:
        return []
    return query_financials(f"SELECT {COLUMNS} FROM financials WHERE {' AND '.join(where)} "
                            f"ORDER BY ticker, metric, fiscal_year")


# ---------------------------------------------------------------- search_reports
MAX_CHUNK_CHARS = 1800


def search_reports(query: str, ticker: str | None = None, year: int | None = None,
                   doc_type: str | None = None, k: int = 5) -> list[dict]:
    hits = search(query, strategy="B", k=k, ticker=ticker or None, year=int(year) if year else None,
                  doc_type=doc_type or None)
    out = []
    for h in hits:
        text = h["text"] if len(h["text"]) <= MAX_CHUNK_CHARS else h["text"][:MAX_CHUNK_CHARS] + " ..."
        out.append({"kind": "report", "text": text, "citation": h["citation"],
                    "source_file": h["source_file"], "page": h["page_start"], "chunk_id": h["chunk_id"],
                    "numbers": []})   # the verifier reads numbers straight from the text
    return out


# ---------------------------------------------------------------- calculate
_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.USub: op.neg, ast.UAdd: op.pos}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max}


def calculate(expression: str) -> float:
    """Evaluate arithmetic WITHOUT eval(): parse to a syntax tree and walk it, allowing only numbers,
    + - * /, small powers (for CAGR), parentheses and abs/round/min/max. Anything else (names, imports, attributes) raises."""
    def walk(n):
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):   # CAGR needs x ** (1/n)
            base, exp = walk(n.left), walk(n.right)
            if abs(exp) > 10:
                raise ValueError("exponent too large")
            return base ** exp
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](walk(n.left), walk(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](walk(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[walk(a) for a in n.args])
        raise ValueError(f"not allowed in a calculation: {ast.dump(n)[:60]}")
    expr = expression.replace(",", "")   # '3,317.1' -> '3317.1' (thousands separators)
    if len(expr) > 300:
        raise ValueError("expression too long")
    return float(walk(ast.parse(expr, mode="eval")))


def fmt(v: float) -> str:
    """Readable result: 2 decimals for big numbers, 4 significant decimals for small ones (growth rates)."""
    return f"{v:,.2f}" if abs(v) >= 100 else f"{v:.4f}".rstrip("0").rstrip(".")


def calc_evidence(label: str, expression: str) -> dict:
    try:
        v = calculate(expression)
        text = f"Calculation: {label} = {fmt(v)} (computed: {expression})"
        nums = [{"value": v, "scale": ""}]
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as e:
        text, nums = f"Calculation FAILED for {label}: {e}", []
    return {"kind": "calc", "text": text, "citation": "calculated from the sources above",
            "source_file": "", "page": None, "numbers": nums}
