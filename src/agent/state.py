"""The agent's shared state: one dict that every node reads and returns updates to.

Every field must be declared here: LangGraph passes a node only the fields of the type its input
parameter is annotated with, and silently drops the rest.

LangGraph merges each node's return value into the state. Most fields are overwritten;
`trace` uses operator.add, so every node APPENDS its log entry instead of replacing the list.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class Evidence(TypedDict, total=False):
    id: int                # [n] used in the answer
    kind: str              # "table" | "report" | "calc"
    text: str              # what the LLM sees
    citation: str          # human-readable source
    source_file: str
    page: int
    numbers: list[dict]    # machine-readable numbers for the verifier: {"value", "scale"}


class AgentState(TypedDict, total=False):
    question: str
    plan: dict
    evidence: list[Evidence]
    searches_done: list[dict]
    attempts: int          # how many extra search rounds the evidence check has asked for
    calcs: list[dict]
    answer: str
    sources: list[str]
    check: dict            # number-verification result
    regenerated: bool
    refused: bool
    pending: list[dict]    # searches waiting to run (from the plan, or from the evidence check)
    feedback: str          # why the last answer was rejected (used by the one rewrite)
    missing: str           # what the evidence check could not find (passed to the answer step)
    next: str              # routing decision written by a node, read by the graph's edge
    trace: Annotated[list[dict], operator.add]
