"""Read-only access to the key-numbers database (used by the agent's query_financials tool in Phase 5).

Two layers of protection, because the SQL will be written by an LLM:
  1. the file is opened with SQLite's mode=ro -> any INSERT/UPDATE/DROP fails inside the database itself;
  2. only a single SELECT / WITH statement is accepted, and results are capped.
"""
from __future__ import annotations

import re
import sqlite3

from src.config import ROOT

DB_PATH = ROOT / "data" / "financials.db"
MAX_ROWS = 200


def connect_readonly() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)


def query(sql: str) -> list[dict]:
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        raise ValueError("only one SQL statement is allowed")
    if not re.match(r"(?is)^(select|with)\b", s):
        raise ValueError("only SELECT queries are allowed")
    with connect_readonly() as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(s).fetchmany(MAX_ROWS)
    return [dict(r) for r in rows]
