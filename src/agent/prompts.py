"""Prompts for the agent's LLM steps. Every step that drives code returns JSON, so code can check it."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src.agent.tools import COLUMNS, TABLE_SCHEMA
from src.config import MANIFEST, ROOT


@lru_cache(maxsize=1)
def companies_text() -> str:
    fin = pd.read_csv(ROOT / "data" / "financials.csv")
    man = pd.read_csv(MANIFEST)
    man = man[man["status"] == "OK"]
    lines = []
    for t, g in fin.groupby("ticker"):
        docs = man[man["ticker"] == t].groupby("year")["doc_type"].apply(lambda s: "/".join(sorted(s))).to_dict()
        doc_txt = "; ".join(f"{y}: {d}" for y, d in sorted(docs.items()))
        lines.append(f"- {t}: {g['company'].iloc[0]} ({g['sector'].iloc[0]}; reports in {g['currency'].mode()[0]}) "
                     f"| documents {doc_txt}")
    return "\n".join(lines)


PLAN = """You plan how to answer a question about Egyptian Exchange (EGX) companies from their official
English reports for fiscal years 2023-2025. You do NOT answer; you decide what to look up.

Companies covered (ticker: name | documents by report year):
{companies}

{schema}

Question: {question}

Classify the question (check "advice" first):
- "advice": asks whether to buy/sell/hold or invest, price targets, or any investment recommendation -
  even about a covered company;
- "lookup": one figure or fact; "comparison": across companies or years; "calculation": needs arithmetic
  (growth, ratio, difference, CAGR); "text": strategy, risks, explanations, events;
- "not_covered": a company or fiscal year outside the list above (e.g. FY2021, or a company not listed);
- "off_topic": not about these companies' reports.
A figure that is NOT one of the table's metrics (e.g. units delivered, subscribers, branches, dividends)
needs a search, not SQL.

Plan the lookups:
- "sql": ONE SQLite SELECT on table financials for every figure that is one of the table's metrics, else null.
  It MUST select these columns: {columns}. Filter by ticker / fiscal_year / metric. No other tables.
- "searches": up to 3 report searches for everything the table cannot answer (text questions, figures
  not among the metrics, or a figure's explanation). Each: {{"query": short keyword query,
  "ticker": one ticker or null, "year": report year 2023-2025 or null}}. Use one search per company.
- "calculations_needed": true if arithmetic is needed after the figures are found.

Return ONLY JSON:
{{"type": "...", "reason": "<one sentence>", "tickers": [...], "years": [...], "metrics": [...],
  "sql": "..." or null, "searches": [...], "calculations_needed": true/false}}"""


CHECK = """You check whether the evidence below is enough to answer the question, and set up any arithmetic.

Question: {question}

Evidence:
{evidence}

Searches already done: {searches_done}

Return ONLY JSON:
{{"sufficient": true/false,
  "missing": "<what is still missing, or empty>",
  "new_searches": [{{"query": "...", "ticker": "..." or null, "year": 2023-2025 or null}}],
  "calculations": [{{"label": "<what it computes, with units>", "expression": "<arithmetic with the numbers copied from the evidence>"}}]}}
Rules:
- new_searches only if something is missing; use DIFFERENT wording or filters than the searches already done.
- calculations only with numbers that appear in the evidence; convert to the same scale first
  (e.g. use the "= ... million" values to compare companies). Percent change = (new - old) / old * 100.
- If the question needs no arithmetic, "calculations": []."""


ANSWER = """You answer questions about Egyptian Exchange (EGX) companies using ONLY the numbered evidence.

Question: {question}

Evidence:
{evidence}

Rules:
1. Every number you write must come from the evidence (or a "Calculation" item). Never compute in your head.
2. Cite the evidence after each fact as [n]. Only cite numbers that exist above.
3. When a key-numbers table item and a report chunk disagree, use the table item (it was checked by hand).
4. Write units and scale (e.g. "EGP 8,460.8 million", "USD 3,254.9 million", "18.5%") and the fiscal year.
5. If the evidence does not answer the question, say clearly that the reports available do not contain it.
   Do not guess, and do not use outside knowledge.
6. Never give investment advice (buy/sell/hold, price targets).
7. Be brief: 1-5 sentences, or a short list for comparisons.
{feedback}
Answer:"""


REFUSAL = {
    "advice": "I can't give investment advice (buy/sell/hold or price targets). I can report what the "
              "companies' own reports say, for example their revenue, profit or stated strategy.",
    "off_topic": "I only answer questions about the 11 EGX-listed companies covered, from their FY2023-FY2025 reports.",
    "not_covered": "That is outside what I cover: 11 EGX-listed companies, fiscal years 2023-2025. {reason}",
}
