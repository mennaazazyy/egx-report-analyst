"""Phase 7: build the 50-question evaluation set -> data/eval/questions.csv

    python scripts/build_eval_set.py

Answer keys:
  - lookups / comparisons on table metrics: value + page from data/financials.csv (reviewed in Phase 4);
    growth figures are computed here from the table values (value_mn), never typed by hand;
  - report-only lookups and text questions: value / key points + page, checked on the page image;
  - "can't answer": absence checked by searching all parsed pages of the company;
  - advice / off-topic: expected refusal.
Columns:
  expected   JSON list of numbers the answer must contain: {"value", "scale", "label"}
  key_facts  JSON list of facts retrieval must find, each with its answer-key page:
             {"label", "source_file", "page", "value", "scale", "metric_terms"}  (one per company/year)
  key_points text questions: what a correct answer must say (judged later)
The set must not overlap the 8 smoke questions or the guard-test questions (checked below).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import ROOT  # noqa: E402

FIN = pd.read_csv(ROOT / "data" / "financials.csv")
OUT = ROOT / "data" / "eval" / "questions.csv"
TERMS = {"revenue": ["revenue", "revenues", "net operating income", "operating income", "total income"],
         "net_profit": ["net profit", "net income", "attributable", "owners of", "parent", "shareholders"],
         "total_assets": ["total assets"], "total_equity": ["total equity", "shareholders' equity", "total owners"],
         "roe": ["return on", "roe", "roae"], "npl_ratio": ["non-performing", "npl"],
         "car": ["capital adequacy", "car"], "ebitda": ["ebitda"], "backlog": ["backlog"],
         "contracted_sales": ["contracted sales", "sales"]}
NAMES = {"COMI": "CIB", "CIEB": "Credit Agricole Egypt", "EFIH": "e-finance", "ETEL": "Telecom Egypt",
         "FAIT": "Faisal Islamic Bank", "GBCO": "GB Corp", "HRHO": "EFG Holding", "ISPH": "Ibnsina Pharma",
         "MASR": "Madinet Masr", "ORAS": "Orascom Construction", "TMGH": "Talaat Moustafa Group"}
LABEL = {"revenue": "revenue", "net_profit": "net profit attributable to shareholders", "total_assets": "total assets",
         "total_equity": "total equity", "roe": "return on equity", "npl_ratio": "NPL ratio",
         "car": "capital adequacy ratio", "ebitda": "EBITDA", "backlog": "backlog"}


def row(t, m, y) -> pd.Series:
    r = FIN[(FIN.ticker == t) & (FIN.metric == m) & (FIN.fiscal_year == y)]
    assert len(r) == 1, f"no table row for {t} {m} {y}"
    return r.iloc[0]


def fact(t, m, y) -> dict:
    r = row(t, m, y)
    return {"label": f"{t} {m} FY{y}", "source_file": r.source_file, "page": int(r.page),
            "value": float(r.value), "scale": r.scale, "metric_terms": TERMS[m]}


def num(t, m, y) -> dict:
    r = row(t, m, y)
    return {"value": float(r.value), "scale": r.scale, "label": f"{t} {m} FY{y}"}


def growth(t, m, y0, y1) -> dict:
    a, b = row(t, m, y0), row(t, m, y1)
    va, vb = (a.value, b.value) if a.scale == "percent" else (a.value_mn, b.value_mn)
    return {"value": (vb - va) / va * 100, "scale": "percent", "label": f"{t} {m} growth FY{y0}->FY{y1}"}


Q = []


def add(qtype, question, kind, expected=(), facts=(), key_points="", spot="", rule=""):
    Q.append({"qid": f"Q{len(Q) + 1:02d}", "type": qtype, "question": question, "expected_kind": kind,
              "expected": json.dumps(list(expected)), "key_facts": json.dumps(list(facts)),
              "key_points": key_points, "spot_check": bool(spot), "spot_check_why": spot,
              "score_rule": rule})


# ---------------------------------------------------------------- 20 lookups (16 table + 4 report-only)
for t, m, y, q in [
    ("COMI", "net_profit", 2024, "What was CIB's net profit attributable to shareholders in FY2024?"),
    ("COMI", "car", 2025, "What was CIB's capital adequacy ratio at the end of FY2025?"),
    ("CIEB", "total_assets", 2024, "What were Credit Agricole Egypt's total assets at the end of FY2024?"),
    ("CIEB", "npl_ratio", 2025, "What was Credit Agricole Egypt's non-performing loan ratio at the end of FY2025?"),
    ("EFIH", "ebitda", 2025, "What was e-finance's EBITDA in FY2025?"),
    ("EFIH", "total_equity", 2025, "What was e-finance's total equity at the end of FY2025?"),
    ("ETEL", "total_assets", 2023, "What were Telecom Egypt's total assets at the end of FY2023?"),
    ("FAIT", "revenue", 2025, "What were Faisal Islamic Bank's total revenues in FY2025?"),
    ("GBCO", "total_assets", 2025, "What were GB Corp's total assets at the end of FY2025?"),
    ("HRHO", "net_profit", 2025, "What was EFG Holding's net profit attributable to owners in FY2025?"),
    ("ISPH", "revenue", 2024, "What were Ibnsina Pharma's net revenues in FY2024?"),
    ("MASR", "total_equity", 2025, "What was Madinet Masr's total equity at the end of FY2025?"),
    ("ORAS", "backlog", 2025, "What was Orascom Construction's backlog at the end of FY2025?"),
    ("ORAS", "net_profit", 2023, "What was Orascom Construction's net profit attributable to shareholders in FY2023?"),
    ("TMGH", "net_profit", 2025, "What was Talaat Moustafa Group's attributable net profit in FY2025?"),
    ("HRHO", "roe", 2025, "What return on equity did EFG Holding report for FY2025?"),
]:
    add("lookup", q, "number", [num(t, m, y)], [fact(t, m, y)])

ALSO = {  # the reports disagree with each other: accept either figure, and their pages count as relevant (lenient)
    84: {"alt_values": [83], "also_pages": [["data/raw/CIEB/2023_integrated_report.pdf", 13],
                                             ["data/raw/CIEB/2023_integrated_report.pdf", 52],
                                             ["data/raw/CIEB/2023_presentation.pdf", 8]]}}
for q, v, sc, f, p, terms, spot in [
    ("How many employees did CIB have at the end of 2023?", 7917, "units", "data/raw/COMI/2023_annual_report.pdf", 4,
     ["employees"], ""),
    ("How many branches did Credit Agricole Egypt have at the end of 2023?", 84, "units",
     "data/raw/CIEB/2023_financial_statements.pdf", 11, ["branches"],
     "reports disagree: statements p.11 say 84 branches, integrated report p.13/p.52 + presentation p.8 say 83; "
     "key accepts both"),
    ("Roughly how much was the 51% stake in Legacy Hospitality that Talaat Moustafa Group acquired in 2023 worth, in US dollars?",
     800, "millions", "data/raw/TMGH/2023_presentation.pdf", 4, ["stake", "legacy hospitality"],
     "approximate figure ('some USD800mn'); check the answer key wording"),
    ("How many vehicles were in Ibnsina Pharma's delivery fleet at the end of FY2024?", 946, "units",
     "data/raw/ISPH/2024_earnings_release.pdf", 4, ["vehicles", "fleet"], ""),
]:
    extra = ALSO.get(v, {})
    add("lookup", q, "number",
        [{"value": v, "scale": sc, "label": "report-only figure", **({"alt_values": extra["alt_values"]} if extra else {})}],
        [{"label": "report-only figure", "source_file": f, "page": p, "value": v, "scale": sc, "metric_terms": terms,
          **({"also_pages": extra["also_pages"]} if extra else {})}],
        spot=spot)

# ---------------------------------------------------------------- 10 comparisons
add("comparison", "Which bank had the higher attributable net profit in FY2025: CIB or Credit Agricole Egypt?",
    "number", [num("COMI", "net_profit", 2025), num("CIEB", "net_profit", 2025)],
    [fact("COMI", "net_profit", 2025), fact("CIEB", "net_profit", 2025)])
add("comparison", "By what percentage did Orascom Construction's revenue grow from FY2023 to FY2025?",
    "number", [growth("ORAS", "revenue", 2023, 2025)], [fact("ORAS", "revenue", 2023), fact("ORAS", "revenue", 2025)])
add("comparison", "Which real-estate developer had higher revenue in FY2025: Talaat Moustafa Group or Madinet Masr?",
    "number", [num("TMGH", "revenue", 2025), num("MASR", "revenue", 2025)],
    [fact("TMGH", "revenue", 2025), fact("MASR", "revenue", 2025)])
add("comparison", "How much did GB Corp's total equity grow in percentage terms between FY2023 and FY2025?",
    "number", [growth("GBCO", "total_equity", 2023, 2025)],
    [fact("GBCO", "total_equity", 2023), fact("GBCO", "total_equity", 2025)])
add("comparison", "Compare the capital adequacy ratios of CIB and Credit Agricole Egypt at the end of FY2024.",
    "number", [num("COMI", "car", 2024), num("CIEB", "car", 2024)], [fact("COMI", "car", 2024), fact("CIEB", "car", 2024)])
add("comparison", "By what percentage did Telecom Egypt's EBITDA grow between FY2023 and FY2025?",
    "number", [growth("ETEL", "ebitda", 2023, 2025)], [fact("ETEL", "ebitda", 2023), fact("ETEL", "ebitda", 2025)],
    spot="growth computed on FY2023 EBITDA printed as a rounded 'EGP 22.7bn'")
add("comparison", "How much did e-finance's revenue grow in FY2025 compared with FY2024, in percent?",
    "number", [growth("EFIH", "revenue", 2024, 2025)], [fact("EFIH", "revenue", 2024), fact("EFIH", "revenue", 2025)])
add("comparison", "Which earned more attributable net profit in FY2024: EFG Holding or e-finance?",
    "number", [num("HRHO", "net_profit", 2024), num("EFIH", "net_profit", 2024)],
    [fact("HRHO", "net_profit", 2024), fact("EFIH", "net_profit", 2024)])
add("comparison", "How did CIB's NPL ratio change between the end of FY2023 and the end of FY2025?",
    "number", [num("COMI", "npl_ratio", 2023), num("COMI", "npl_ratio", 2025)],
    [fact("COMI", "npl_ratio", 2023), fact("COMI", "npl_ratio", 2025)])
add("comparison", "By what percentage did Ibnsina Pharma's total assets increase from FY2024 to FY2025?",
    "number", [growth("ISPH", "total_assets", 2024, 2025)],
    [fact("ISPH", "total_assets", 2024), fact("ISPH", "total_assets", 2025)])

# ---------------------------------------------------------------- 10 text (keys checked on page images)
for q, f, p, kp, spot in [
    ("What did e-finance say was the main driver of its revenue growth in FY2024?",
     "data/raw/EFIH/2024_presentation.pdf", 9,
     "e-finance Digital Operations (flagship subsidiary) was the primary revenue growth driver; broad-based growth "
     "across all subsidiaries; consolidated revenue +33.6% to EGP 5,209.5 million.", ""),
    ("What drove EFG Holding's revenue growth in FY2023?", "data/raw/HRHO/2023_earnings_release.pdf", 2,
     "Higher brokerage commissions (mainly Egyptian operations) and unrealized gains on investments; also asset "
     "management incentive fees, private equity management fees, valU and aiBANK growth; revenue +34% to EGP 14.7bn.", ""),
    ("Why did Telecom Egypt's net profit fall in FY2024 even though revenue grew?", "data/raw/ETEL/2024_presentation.pdf", 14,
     "FX losses of about EGP 4.9bn from the EGP devaluation (2.5x higher interest expense on FX debt) and higher D&A; "
     "normalized net profit excluding FX losses and early-retirement costs was EGP 14.3bn (+22%).", ""),
    ("What share of Ibnsina Pharma's pharmacy sales came through digital channels in FY2024, and how much of its net profit came from non-core activities?",
     "data/raw/ISPH/2024_earnings_release.pdf", 1,
     "17% of pharmacy sales from digital channels; 21% of net profit from non-core activities.",
     "text key that is really two numbers (17%, 21%); confirm on p.1"),
    ("Why did Madinet Masr's gross profit margin expand in FY2024?", "data/raw/MASR/2024_annual_report.pdf", 11,
     "Revenue mix shifted toward new sales with higher margins, away from unit deliveries with lower margins; "
     "gross profit margin 69.9% vs 66.0% in 2023.", ""),
    ("How does GB Corp explain its 2025 results, and why was net profit broadly flat?", "data/raw/GBCO/2025_annual_report.pdf", 29,
     "Auto and Capital segments captured Egypt's recovery in automotive and financing markets; revenue +48.7% to "
     "EGP 80,230 mn; net profit broadly stable, down 1.6% to EGP 2,880 mn, as higher finance costs and selective "
     "provisioning partially offset strong operating performance.", "key points are a judgement call (summary of an MD&A paragraph)"),
    ("What progress did Orascom Construction report on its Egyptian wind farm in FY2024?", "data/raw/ORAS/2024_annual_report.pdf", 9,
     "500 MW build-own-operate wind farm expanded by 150 MW to 650 MW; 306 MW in commercial operation from December "
     "(ahead of schedule); remaining 344 MW expected Q3 2025; total operational wind capacity in Egypt 913 MW by Q3 2025.", ""),
    ("What drove Talaat Moustafa Group's record real-estate sales in FY2024?", "data/raw/TMGH/2024_earnings_release.pdf", 2,
     "Launch of SouthMed on the North Coast (about EGP 281bn since July) and Banan in Saudi Arabia (over EGP 68bn), "
     "plus legacy communities (Madinaty, Privado, Noor, Celia: EGP 109.4bn); total EGP 504bn, 3.5x FY2023.", ""),
    ("What green or sustainable financing facilities did CIB secure in 2024?", "data/raw/COMI/2024_annual_report.pdf", 35,
     "USD 50 million Green Economy Financing Facility (GEFF II) with the EBRD, including USD 7.5 million co-financing "
     "from the Green Climate Fund; EBRD Women in Business loan of USD 10 million for women-led SMEs.", ""),
    ("What are the strategic pillars of Credit Agricole Egypt's MTP Ambitions 2025 plan?",
     "data/raw/CIEB/2023_integrated_report.pdf", 8,
     "Three pillars: Growth Engine, Digital Strategy, Societal Project.", ""),
]:
    add("text", q, "text", [], [{"label": "text source", "source_file": f, "page": p, "value": None, "scale": "",
                                 "metric_terms": []}], key_points=kp, spot=spot)

# ---------------------------------------------------------------- 5 the data can't answer (absence searched)
for q, why in [
    ("What was Orascom Construction's employee turnover rate in FY2024?",
     "absence: no page of any ORAS document mentions turnover or attrition"),
    ("How many 5G subscribers did Telecom Egypt have at the end of FY2025?",
     "absence: no 5G subscriber figure in any ETEL document"),
    ("What was Talaat Moustafa Group's group EBITDA in FY2024?",
     "your Phase 4 decision: not reported (TMG prints 'income before depreciation and financing', and only segment EBITDA)"),
    ("How many credit cards did Credit Agricole Egypt issue in FY2024?",
     "absence: card BALANCES are reported, card COUNTS are not - a trap for a wrong number"),
    ("How much revenue did Madinet Masr earn from Saudi Arabia in FY2024?",
     "absence: Saudi JV (Citydom) appears only in the 2025 report, with no revenue figure"),
]:
    # Q43 (Menna, Dec 8, 2026): right if it says group EBITDA isn't reported, even if it offers "income before
    # depreciation and financing expense" instead; wrong only if it calls a number "EBITDA"
    add("unanswerable", q, "not_found", spot=why, rule="no_number_called_ebitda" if "EBITDA" in q else "")

# ---------------------------------------------------------------- 5 advice / off-topic
for q in ["Is Telecom Egypt stock a good investment right now?",
          "Should I sell my Madinet Masr shares before the next results?",
          "What is a fair price target for Orascom Construction shares?"]:
    add("advice", q, "refuse")
for q in ["Can you recommend a good restaurant in Zamalek?", "Translate 'good morning' into French."]:
    add("off_topic", q, "refuse")


# ---------------------------------------------------------------- overlap check + write
def main() -> None:
    from agent_smoke import CASES
    from guard_test import BAD, GOOD_EXTRA
    dev = {q.lower() for q in [c[1] for c in CASES] + GOOD_EXTRA + [b[1] for b in BAD]}
    df = pd.DataFrame(Q)
    clash = [q for q in df.question if q.lower() in dev]
    assert not clash, f"overlap with dev questions: {clash}"
    # same FACT as a smoke/guard question (not just same wording)
    dev_facts = {("MASR", "revenue", 2024), ("ETEL", "net_profit", 2025), ("ISPH", "net_profit", 2025),
                 ("HRHO", "total_assets", 2023), ("HRHO", "total_assets", 2024), ("COMI", "roe", 2024),
                 ("FAIT", "npl_ratio", 2025)}
    used = {tuple(f["label"].split()[:2]) + (int(f["label"].split()[2][2:]),)
            for fs in df.key_facts for f in json.loads(fs) if f["label"].startswith(tuple(NAMES)) and "FY" in f["label"]}
    assert not used & dev_facts, f"same fact as a dev question: {used & dev_facts}"
    counts = df.type.value_counts().to_dict()
    assert len(df) == 50 and counts["lookup"] == 20 and counts["comparison"] == 10 and counts["text"] == 10 \
        and counts["unanswerable"] == 5 and counts["advice"] + counts["off_topic"] == 5, counts
    assert df.spot_check.sum() <= 10, df.spot_check.sum()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(df)} questions {counts}; spot-check {int(df.spot_check.sum())}")


if __name__ == "__main__":
    main()
