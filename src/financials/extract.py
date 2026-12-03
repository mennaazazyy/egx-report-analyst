"""LLM-drafted extraction of key financial numbers, with automatic checks against the PDF.

Pipeline for one (company, fiscal year):
  1. for each metric, retrieve candidate chunks with the Phase 3 search (strategy B = one page per chunk)
  2. ONE LLM call with all candidate chunks numbered [1..n] -> JSON: value as written, unit, chunk, quote
  3. auto-checks: is the number really printed on that PDF page? (catches hallucinated numbers)
Every draft is then reviewed by a human (scripts/review_financials.py) before it enters the table.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import pandas as pd
import pymupdf

from src import config
from src.retrieval import embed as emb
from src.retrieval.search import search

CHUNKS_PER_METRIC = 4
SCALES = {"units": 1e-6, "thousands": 1e-3, "millions": 1.0, "billions": 1e3}


# ----------------------------------------------------------------- what to extract
def load_metrics() -> pd.DataFrame:
    return pd.read_csv(config.ROOT / "data" / "metrics.csv")


def metrics_for(sector: str) -> pd.DataFrame:
    m = load_metrics()
    applies = m["applies_to"].apply(lambda a: a == "all" or sector in a.split(";"))
    return m[applies]


def targets() -> list[dict]:
    """One target per (ticker, fiscal_year): which report year to read and which metrics."""
    man = pd.read_csv(config.MANIFEST)
    man = man[man["status"].str.startswith("OK")]
    out = []
    for ticker, g in man.groupby("ticker"):
        sector, years = g["sector"].iloc[0], set(g["year"])
        for fy in (2023, 2024, 2025):
            if fy in years:
                doc_year, source_note = fy, "own report"
            elif fy + 1 in years:      # no report for this year -> comparative column of next year's
                doc_year, source_note = fy + 1, f"comparative in FY{fy + 1} report (may be restated)"
            else:
                continue
            out.append({"ticker": ticker, "sector": sector, "fiscal_year": fy, "doc_year": doc_year,
                        "source_note": source_note, "metrics": metrics_for(sector)["metric"].tolist()})
    return out


# ----------------------------------------------------------------- LLM
PROMPT = """You extract financial figures from company reports. Use ONLY the numbered context chunks.

Company: {company} ({ticker}), sector: {sector}
Target: fiscal year {fy} (full year ending in {fy}). Reports often show several years or quarters side by
side: take the column for FY {fy} (full year), never a quarter (Q4), never another year.

Metrics to find:
{metric_list}

Rules:
- "value": the number EXACTLY as printed in the chunk (keep commas, decimals, parentheses), no unit words.
- Do not calculate, convert or round anything. If a metric is not clearly stated for FY {fy}, return null.
- "currency": EGP, USD or other code as stated ("%" for percentages). "scale": units, thousands, millions,
  billions or percent - read it from table headers / captions like "(EGP thousands)" or "USD million".
- "chunk": the number of the chunk that contains the value.
- "quote": the shortest exact text from that chunk (max ~150 characters) showing the label and the value.
- Prefer consolidated figures over standalone/separate ones.

Return ONLY a JSON object with exactly these keys: {keys}
Each value is null or {{"value": "...", "currency": "...", "scale": "...", "chunk": 1, "quote": "..."}}

Context:
{context}"""


@lru_cache(maxsize=1)
def _llm():
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
    # thinking off: extraction is find-and-copy; reasoning tokens added ~7s and empty answers at low limits
    return ChatNVIDIA(model=config.LLM_MODEL, api_key=config.NVIDIA_API_KEY, temperature=0,
                      max_completion_tokens=3000, model_kwargs={"chat_template_kwargs": {"enable_thinking": False}})


def _parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def gather_chunks(t: dict) -> list[dict]:
    """Retrieve candidate chunks for every metric of this target; de-duplicated, in order."""
    metrics = load_metrics().set_index("metric")
    seen, chunks = set(), []
    for metric in t["metrics"]:
        q = f"{metrics.loc[metric, 'search_query']} FY {t['fiscal_year']}"
        for h in search(q, strategy="B", k=CHUNKS_PER_METRIC, ticker=t["ticker"], year=t["doc_year"]):
            if h["chunk_id"] not in seen:
                seen.add(h["chunk_id"])
                chunks.append(h)
    return chunks


def ask_llm(t: dict, company: str, chunks: list[dict]) -> dict:
    metrics = load_metrics().set_index("metric")
    metric_list = "\n".join(f"- {m}: {metrics.loc[m, 'definition']}" for m in t["metrics"])
    context = "\n\n".join(
        f"[{i}] ({c['doc_type'].replace('_', ' ')} FY{c['year']}, p.{c['page_start']})\n{c['text']}"
        for i, c in enumerate(chunks, 1))
    prompt = PROMPT.format(company=company, ticker=t["ticker"], sector=t["sector"], fy=t["fiscal_year"],
                           metric_list=metric_list, keys=", ".join(t["metrics"]), context=context)
    last_err = None
    for _ in range(2):
        emb._limiter.wait()
        out = _llm().invoke(prompt).content
        try:
            return _parse_json(out)
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
    raise RuntimeError(f"LLM returned invalid JSON twice for {t['ticker']} FY{t['fiscal_year']}: {last_err}")


# ----------------------------------------------------------------- values + checks
def parse_number(raw: str) -> float | None:
    """'3,254.9' -> 3254.9 ; '(44,635)' -> -44635 ; '21.2%' -> 21.2"""
    if raw is None:
        return None
    s = str(raw).strip()
    neg = s.startswith("(") and s.endswith(")") or s.startswith("-") or s.startswith("−")
    digits = re.sub(r"[^\d.]", "", s)
    if not digits or digits == ".":
        return None
    try:
        v = float(digits)
    except ValueError:
        return None
    return -v if neg else v


def normalize_scale(scale: str | None, currency: str | None) -> str | None:
    s = f"{scale or ''} {currency or ''}".lower()
    if "%" in s or "percent" in s:
        return "percent"
    for word, norm in (("bn", "billions"), ("billion", "billions"), ("million", "millions"), ("mn", "millions"),
                       ("thousand", "thousands"), ("000", "thousands"), ("unit", "units")):
        if word in s:
            return norm
    return None


def normalize_currency(currency: str | None) -> str | None:
    c = (currency or "").upper()
    if "%" in c or "PERCENT" in c:
        return "%"
    if "$" in c:
        return "USD"
    for code in ("EGP", "USD", "EUR"):
        if code in c:
            return code
    if "LE" in c.replace(".", "").split() or "POUND" in c:     # "L.E." / "LE" = livre égyptienne
        return "EGP"
    return c.split()[0] if c.split() else None


@lru_cache(maxsize=64)
def _doc(path: str):
    return pymupdf.open(str(config.ROOT / path))


def page_text(source_file: str, page: int) -> str:
    return re.sub(r"\s+", " ", _doc(source_file)[page - 1].get_text())


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9.,%()]", "", s.lower())


def auto_check(value_raw: str, quote: str, source_file: str, page: int) -> list[str]:
    """Problems found automatically ([] = passed). The number must be printed on the cited page."""
    issues = []
    text = page_text(source_file, page)
    core = re.sub(r"[()%\s]", "", str(value_raw))
    if core and core not in text.replace(" ", ""):
        issues.append("number not on page")
    # Quote check only for prose: table quotes use our '|' row format, which the raw PDF text
    # never matches (labels and numbers sit on separate lines there).
    if quote and "|" not in quote and _squash(quote)[:60] not in _squash(text):
        issues.append("quote not verbatim")
    return issues


def find_number_page(value_raw: str, chunks: list[dict]) -> tuple[str, int] | None:
    """When the cited page lacks the number: the first retrieved page where it IS printed (review hint)."""
    core = re.sub(r"[()%\s]", "", str(value_raw))
    for c in chunks:
        if core in page_text(c["source_file"], c["page_start"]).replace(" ", ""):
            return c["source_file"], c["page_start"]
    return None


def to_rows(t: dict, company: str, chunks: list[dict], answer: dict) -> list[dict]:
    rows = []
    for metric in t["metrics"]:
        base = {"row_id": f"{t['ticker']}_{t['fiscal_year']}_{metric}", "ticker": t["ticker"], "company": company,
                "sector": t["sector"], "fiscal_year": t["fiscal_year"], "metric": metric,
                "source_note": t["source_note"]}
        a = answer.get(metric)
        n = a.get("chunk") if isinstance(a, dict) else None
        if not isinstance(a, dict) or not a.get("value") or not isinstance(n, int) or not 1 <= n <= len(chunks):
            rows.append({**base, "llm_value_raw": None, "auto_check": "not_found"})
            continue
        c = chunks[n - 1]
        scale = normalize_scale(a.get("scale"), a.get("currency"))
        currency = normalize_currency(a.get("currency"))
        issues = auto_check(a["value"], a.get("quote", ""), c["source_file"], c["page_start"])
        if scale is None:
            issues.append("unknown scale")
        hint = find_number_page(a["value"], chunks) if "number not on page" in issues else None
        rows.append({**base, "llm_value_raw": str(a["value"]), "llm_value": parse_number(a["value"]),
                     "llm_currency": currency, "llm_scale": scale,
                     "llm_source_file": c["source_file"], "llm_doc_type": c["doc_type"], "llm_page": c["page_start"],
                     "llm_quote": a.get("quote", ""), "auto_check": "; ".join(issues) or "ok",
                     "hint_source_file": hint[0] if hint else None, "hint_page": hint[1] if hint else None})
    return rows


def value_in_millions(value: float | None, scale: str | None) -> float | None:
    if value is None or scale not in SCALES:
        return None
    return round(value * SCALES[scale], 4)
