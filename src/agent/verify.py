"""Answer verification in plain code (no LLM): every number in the answer must be backed by the evidence.

Why code and not another LLM call: an LLM checker can make the same mistake as the writer; a rule
("this number appears in the evidence, allowing for rounding and scale") is deterministic and testable.

Matching allows for:
  - scale words: "EGP 8.5 billion" vs the table's 8,460,758,977 (units) or 8,460.8 (millions);
  - rounding: a number written with d decimals stands for +- half of its last digit
    (8.5 billion covers 8.45-8.55 billion), nothing looser.
"""
from __future__ import annotations

import re

MULT = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9}
SCALE_MULT = {"units": 1.0, "thousands": 1e3, "millions": 1e6, "billions": 1e9}
NUM = re.compile(r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)\s*(%|percent\b|per cent\b|thousand\b|million\b|billion\b|"
                 r"mn\b|bn\b|m\b|b\b|k\b)?", re.I)
# [1] [1, 3] [1-3] [1–3] [1; 2] [1, 3-5]  (ranges are expanded by cited_ids)
CITE = re.compile(r"\[(\d+(?:\s*[-–—]\s*\d+)?(?:\s*[,;]\s*\d+(?:\s*[-–—]\s*\d+)?)*)\]")
NOT_FOUND = re.compile(r"(do(es)?|did) not (contain|include|provide|state|mention|disclose|report|cover)|"
                       r"not (available|found|disclosed|reported|provided|stated|mentioned) in|"
                       r"no (information|data|mention|figure)|cannot (find|confirm)|could not (find|confirm)|"
                       r"outside what i cover|can't give investment advice", re.I)


def cited_ids(text: str) -> set[int]:
    """All evidence ids cited in the text; '[2-4]' -> {2, 3, 4}. Ranges are capped at 30 ids."""
    out: set[int] = set()
    for group in CITE.findall(text):
        for part in re.split(r"\s*[,;]\s*", group):
            ends = [int(x) for x in re.split(r"\s*[-–—]\s*", part) if x]
            if len(ends) == 2 and 0 < ends[1] - ends[0] <= 30:
                out.update(range(ends[0], ends[1] + 1))
            else:
                out.update(ends)
    return out


def extract_numbers(text: str) -> list[dict]:
    """-> [{"value", "decimals", "kind": "percent"|"scaled"|"plain", "mult", "raw"}]"""
    text = CITE.sub(" ", text)
    out = []
    for m in NUM.finditer(text):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        digits = raw.replace(",", "")
        try:
            v = float(digits)
        except ValueError:
            continue
        dec = len(digits.split(".")[1]) if "." in digits else 0
        if unit in ("%", "percent", "per cent"):
            kind, mult = "percent", 1.0
        elif unit:
            kind, mult = "scaled", MULT[unit]
        else:
            kind, mult = "plain", 1.0
        out.append({"value": v, "decimals": dec, "kind": kind, "mult": mult, "raw": m.group(0).strip()})
    return out


def is_ignorable(n: dict) -> bool:
    v = n["value"]
    if n["kind"] == "plain" and n["decimals"] == 0 and "," not in n["raw"]:
        if 1990 <= v <= 2035:          # a year
            return True
        if abs(v) < 10:                # small counts / list numbering ("3 companies", "1.")
            return True
    return False


def evidence_numbers(evidence: list[dict]) -> list[tuple[float, float | None, bool]]:
    """-> (value, multiplier or None if the scale is unknown, is_percent)"""
    out = []
    for e in evidence:
        for n in e.get("numbers", []):
            if n.get("value") is None:
                continue
            s = n.get("scale") or ""
            out.append((float(n["value"]), SCALE_MULT.get(s), s == "percent"))
        if e.get("numbers"):        # table rows / calculations carry exact numbers + scale: don't guess
            continue
        for n in extract_numbers(e.get("text", "")):   # report chunks: scale unknown unless written
            if n["kind"] == "percent":
                out.append((n["value"], None, True))
            elif n["kind"] == "scaled":
                out.append((n["value"], n["mult"], False))
            else:
                out.append((n["value"], None, False))   # a table cell: scale is in a header we don't parse
    return out


def supported(n: dict, ev: list[tuple[float, float | None, bool]]) -> bool:
    tol = 0.5 * 10 ** (-n["decimals"]) * (1 + 1e-9) + 1e-12
    a = abs(n["value"])
    for v, mult, is_pct in ev:
        v = abs(v)
        if n["kind"] == "percent":
            if abs(a - v) <= tol:
                return True
            continue
        if is_pct:
            continue
        a_abs = a * n["mult"]
        candidates = [mult] if mult else [1.0, 1e3, 1e6, 1e9]
        for m in candidates:
            e_abs = v * m
            if n["kind"] == "scaled":
                if abs(a_abs - e_abs) <= tol * n["mult"]:
                    return True
            else:   # plain number in the answer: same digits, or the same amount shown in another scale
                if any(abs(a * s - e_abs) <= tol * s for s in (1.0, 1e3, 1e6, 1e9)):
                    return True
    return False


def check_answer(answer: str, evidence: list[dict], question: str = "") -> dict:
    ev = evidence_numbers(evidence)
    in_question = {n["value"] for n in extract_numbers(question)}
    nums = [n for n in extract_numbers(answer) if not is_ignorable(n) and n["value"] not in in_question]
    unsupported = [n["raw"] for n in nums if not supported(n, ev)]
    ids = {e["id"] for e in evidence}
    cited = cited_ids(answer)
    bad_cites = sorted(cited - ids)
    # an answer that states facts from evidence must cite it; "not found" / refusal statements need not
    uncited = bool(evidence) and not (cited & ids) and not NOT_FOUND.search(answer)
    return {"ok": not unsupported and not bad_cites and not uncited, "numbers_checked": len(nums),
            "unsupported": unsupported, "bad_citations": bad_cites, "no_citations": uncited,
            "cited": sorted(cited & ids)}
