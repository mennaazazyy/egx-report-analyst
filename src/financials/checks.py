"""Sanity checks on the final key-numbers table (cross-row checks the per-row page check can't do).

Jump check: a company's metric rarely moves more than 10x from one fiscal year to the next, but a
scale error (thousands read as units, millions as billions) moves it by exactly 1000x. So a >10x
jump between consecutive years of the same company + metric is flagged for a human to look at.
It is a flag, not a verdict: a real 10x move (e.g. a one-off gain) is possible, and the check cannot
say WHICH of the two years is wrong.
"""
from __future__ import annotations

import pandas as pd

JUMP_FACTOR = 10.0


def year_jumps(df: pd.DataFrame, factor: float = JUMP_FACTOR) -> pd.DataFrame:
    """Rows where |value| changes by more than `factor` (either direction) vs. the previous
    available fiscal year of the same ticker + metric. Compares value_mn (money, in millions)
    or the raw value (percentages). Zero / missing values are skipped (ratio undefined)."""
    d = df.copy()
    d["_v"] = d["value_mn"].where(d["scale"] != "percent", d["value"]).abs()
    d = d[d["_v"].notna() & (d["_v"] > 0)].sort_values(["ticker", "metric", "fiscal_year"])
    d["prev_year"] = d.groupby(["ticker", "metric"])["fiscal_year"].shift()
    d["prev_v"] = d.groupby(["ticker", "metric"])["_v"].shift()
    d["ratio"] = d["_v"] / d["prev_v"]
    hits = d[(d["ratio"] > factor) | (d["ratio"] < 1 / factor)].copy()
    hits["prev_year"] = hits["prev_year"].astype(int)
    hits["ratio"] = hits["ratio"].round(4)
    return hits[["ticker", "metric", "prev_year", "fiscal_year", "prev_v", "_v", "ratio"]].rename(
        columns={"prev_v": "prev_value", "_v": "value"})


def jump_labels(df: pd.DataFrame, factor: float = JUMP_FACTOR) -> pd.Series:
    """One label per row of df ('' if fine). BOTH rows of a jump are labelled, because either year
    may be the wrong one: 'x1354 vs FY2024' on the later row, 'x1354 vs FY2025' on the earlier one."""
    out = pd.Series("", index=df.index)
    key = df.set_index(["ticker", "metric", "fiscal_year"]).index
    for idx, h in year_jumps(df, factor).iterrows():
        r = f"x{h['ratio']:.4g}"
        out[idx] = "; ".join(filter(None, [out[idx], f"{r} vs FY{h['prev_year']}"]))
        prev = df.index[key.get_loc((h["ticker"], h["metric"], h["prev_year"]))]
        out[prev] = "; ".join(filter(None, [out[prev], f"{r} vs FY{h['fiscal_year']}"]))
    return out
