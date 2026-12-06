"""Second check (maker-checker): a DIFFERENT, larger model re-checks rows that passed the auto-check.

Maker   = nemotron-3.5-lightning-30b (extraction, thinking off)
Checker = nemotron-3-ultra-550b      (verification, thinking ON: aligning headers to columns is reasoning)

The auto-check only proves the number is printed on the page. This check asks what the auto-check
can't: is it in the column for the target fiscal year, and is that column the FULL year (not Q4/9M/H1)?
Fail-safe: any error or unreadable answer counts as a disagreement -> the row goes to the human.
"""
from __future__ import annotations

import json
from functools import lru_cache

from src import config
from src.financials.extract import _parse_json, load_metrics, parse_number
from src.ingest.parse import page_to_text
from src.retrieval import embed as emb

CHECKER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"

PROMPT = """You are auditing a figure that another model extracted from a company report page.

Company: {company} ({ticker})
Metric: {label} - {definition}
Target period: fiscal year {fy}, FULL YEAR.
Claimed value (as printed): {value} {currency} {scale}

Check ONLY these two things, using the page below:
1. fiscal_year_ok: the claimed value sits in the column / sentence for fiscal year {fy}
   (not the prior-year or next-year comparative column).
2. full_year_ok: that figure is for the full fiscal year (or the year-end balance for balance-sheet items),
   not a quarter (Q4), nine months (9M), half year (H1) or other partial period.
If the value appears several times, it is enough that one occurrence satisfies both.

Return ONLY JSON:
{{"fiscal_year_ok": true/false, "full_year_ok": true/false, "value_for_target_period": "<value you see for FY{fy} full year, or null>", "reason": "<one sentence>"}}

Page {page} of {doc}:
{page_text}"""


@lru_cache(maxsize=1)
def _checker():
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
    # timeout 300s (default 60s): on dense pages (e.g. a bank balance sheet) Ultra reasons for >60s
    return ChatNVIDIA(model=CHECKER_MODEL, api_key=config.NVIDIA_API_KEY, temperature=0,
                      max_completion_tokens=6000, timeout=300)


@lru_cache(maxsize=1)
def _pages() -> dict:
    out = {}
    with (config.DATA_PROCESSED / "pages.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            p = json.loads(line)
            out[(p["source_file"], p["page"])] = p
    return out


def is_agreement(res: dict, claimed_raw: str) -> bool:
    """Agree only if both yes/no answers are true AND the value Ultra sees for the target period
    matches the claimed one. The yes/no questions alone missed e.g. a regional segment figure taken
    as group total assets: right year, full year, wrong row; Ultra said so in its reason and its value.
    A self-contradiction (yes/yes but a different value) is routed to the human."""
    if not (res.get("fiscal_year_ok") is True and res.get("full_year_ok") is True):
        return False
    seen = parse_number(res.get("value_for_target_period"))
    claimed = parse_number(claimed_raw)
    if seen is None or claimed is None:
        return True          # Ultra gave no value to compare -> rely on the two answers
    return abs(abs(seen) - abs(claimed)) <= 1e-9 * max(1.0, abs(claimed))


def check_row(r: dict) -> dict:
    """-> {"agree": bool, "fiscal_year_ok", "full_year_ok", "value_for_target_period", "reason"}"""
    m = load_metrics().set_index("metric").loc[r["metric"]]
    page = _pages().get((r["llm_source_file"], int(r["llm_page"])))
    if page is None:
        return {"agree": False, "reason": "page text not available (fail-safe -> human)"}
    prompt = PROMPT.format(
        company=r["company"], ticker=r["ticker"], label=m["label"], definition=m["definition"],
        fy=r["fiscal_year"], value=r["llm_value_raw"], currency=r.get("llm_currency") or "",
        scale=r.get("llm_scale") or "", page=int(r["llm_page"]),
        doc=r["llm_source_file"].split("/")[-1], page_text=page_to_text(page))
    try:
        emb._limiter.wait()
        ans = _parse_json(_checker().invoke(prompt).content)
        return {"agree": is_agreement(ans, r["llm_value_raw"]), **ans}
    except Exception as e:          # fail-safe: never auto-accept on an error
        return {"agree": False, "reason": f"checker error (fail-safe -> human): {type(e).__name__}: {str(e)[:150]}"}
