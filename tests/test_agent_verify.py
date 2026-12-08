"""Unit tests for the code-only parts of the agent (no API calls)."""
import pytest

from src.agent.tools import calculate
from src.agent.verify import check_answer

MASR = {"id": 1, "kind": "table", "text": "Madinet Masr (MASR) FY2024 revenue: 8,460,758,977 EGP (= 8,460.8 EGP million)",
        "numbers": [{"value": 8460758977, "scale": "units"}, {"value": 8460.758977, "scale": "millions"}]}
ORAS = {"id": 2, "kind": "table", "text": "Orascom Construction (ORAS) FY2024 revenue: 3,254.9 USD million",
        "numbers": [{"value": 3254.9, "scale": "millions"}]}
CHUNK = {"id": 3, "kind": "report", "text": "| Net Profit | 22,555 | 10,098 | 123% |", "numbers": []}
CAR = {"id": 4, "kind": "table", "text": "CIEB FY2023 car: 18.5% %", "numbers": [{"value": 18.5, "scale": "percent"}]}
EV = [MASR, ORAS, CHUNK, CAR]


@pytest.mark.parametrize("answer", [
    "Madinet Masr's FY2024 revenue was EGP 8.5 billion [1].",          # rounded, other scale
    "Revenue reached EGP 8,460.8 million [1].",
    "Revenue was EGP 8,460,758,977 [1].",
    "Orascom's revenue was USD 3,254.9 million (USD 3.25 bn) [2].",
    "Telecom Egypt's net profit was EGP 22,555 million [3], up 123% [3].",  # chunk number, unknown scale
    "Its capital adequacy ratio was 18.5% in FY2023 [4].",              # year ignored
])
def test_supported(answer):
    r = check_answer(answer, EV)
    assert r["ok"], r


@pytest.mark.parametrize("answer,bad", [
    ("Revenue was EGP 9.1 billion [1].", "9.1 billion"),               # wrong number
    ("Revenue was EGP 8,460.8 billion [1].", "8,460.8 billion"),       # right digits, wrong scale
    ("Its capital adequacy ratio was 19.5% [4].", "19.5%"),
])
def test_unsupported(answer, bad):
    r = check_answer(answer, EV)
    assert not r["ok"] and bad in r["unsupported"], r


def test_bad_citation():
    r = check_answer("Revenue was EGP 8.5 billion [7].", EV)
    assert r["bad_citations"] == [7] and not r["ok"]


def test_number_from_question_is_ignored():
    assert check_answer("Above EGP 5,000 million: Madinet Masr [1].", EV, "Which had revenue above EGP 5,000 million?")["ok"]


def test_calculate_safe():
    assert calculate("(3,317.1-2,500)/2500*100") == pytest.approx(32.684)
    assert calculate("(3254.9/2500)**(1/2)-1") == pytest.approx(0.14103, rel=1e-4)
    for bad in ["__import__('os')", "x + 1", "open('f')", "9**9**9", "().__class__"]:
        with pytest.raises(Exception):
            calculate(bad)


@pytest.mark.parametrize("text,ids", [
    ("a [1] b [2, 3]", {1, 2, 3}), ("a [1-3]", {1, 2, 3}), ("a [1–3]", {1, 2, 3}),
    ("a [1; 4]", {1, 4}), ("a [1, 3-5]", {1, 3, 4, 5}), ("no cites", set()), ("[2-1]", {2, 1}),
])
def test_cited_ids(text, ids):
    from src.agent.verify import cited_ids
    assert cited_ids(text) == ids


def test_range_citation_counts():
    r = check_answer("Revenue was EGP 8.5 billion and USD 3,254.9 million [1-2].", EV)
    assert r["ok"] and r["cited"] == [1, 2]


def test_facts_without_citation_fail():
    r = check_answer("Madinet Masr's FY2024 revenue was EGP 8.5 billion.", EV)
    assert not r["ok"] and r["no_citations"]


def test_not_found_needs_no_citation():
    assert check_answer("The reports do not contain Telecom Egypt's revenue from Brazil.", EV)["ok"]
