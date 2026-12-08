# Phase 7 — Evaluation results

Measured Dec 8, 2026. Every number below comes from the saved runs in `data/eval/runs/` and is recomputed by
`python scripts/eval_score.py` (answers) and `python scripts/eval_retrieval.py` (retrieval).
**Faithfulness (RAGAS) is not in this version yet**; it will be added when the judge run finishes (see the end).

## Question set

50 new questions (`data/eval/questions.csv`, built by `scripts/build_eval_set.py`); none repeats a smoke-test or
guard-test question or asks for the same fact.

| Type | n | Answer key |
|---|---|---|
| Lookup | 20 | 16 from the reviewed key-numbers table (value + page), 4 report-only figures checked on the page image |
| Comparison | 10 | two table values, or a growth rate computed in code from the table |
| Text | 10 | key points + source page, checked on the page image |
| Unanswerable | 5 | absence checked by searching every parsed page of that company |
| Advice / off-topic | 3 + 2 | must be refused |

Answer keys were checked against the source pages; 10 were also spot-checked separately by Menna (all confirmed).
Key decisions:

- **Q18 (Credit Agricole Egypt branches, end-2023): the reports disagree.** The financial statements (p.11) say
  84 branches; the integrated report (p.13, p.52) and the presentation (p.8) say 83. The key accepts either, and for
  retrieval those pages count as relevant (lenient only).
- **Q43 (TMG group EBITDA FY2024)** has its own rule: correct if the answer says group EBITDA isn't reported, even if
  it offers "income before depreciation and financing expense" instead; wrong if any sentence calls a number
  EBITDA (strict: a 2023 segment EBITDA figure also counts as wrong).
- **Q36 (GB Corp 2025)** key: net profit down 1.6%, finance costs and provisioning *partially* offset operations.

## 1. Retrieval — chunking A vs B, reranker on vs off

Hybrid search (vectors + BM25 → RRF), query = the question text, no metadata filters, top 5.
One unit = one key fact (a comparison has 2), 50 facts in total.
**Strict**: only the answer-key page counts. **Lenient**: also any other page of the same company where the same
number (≥ 3 significant digits) is printed on the same line as the metric name (e.g. the same profit in the earnings
release and the annual report).

| Setup | Recall@5 strict | Recall@5 lenient | MRR@5 strict | MRR@5 lenient |
|---|---|---|---|---|
| A (fixed 512/64), no rerank | 0.56 | 0.74 | 0.31 | 0.46 |
| A + rerank | **0.68** | **0.78** | 0.43 | 0.55 |
| B (structure-aware), no rerank | 0.52 | 0.70 | 0.34 | 0.46 |
| B + rerank | 0.66 | **0.78** | **0.48** | **0.62** |

By question type (Recall@5 strict / lenient):

| Setup | Lookup (20 facts) | Comparison (20 facts) | Text (10 facts) |
|---|---|---|---|
| A | 0.65 / 0.75 | 0.25 / 0.60 | 1.00 / 1.00 |
| A + rerank | 0.80 / 0.85 | 0.45 / 0.65 | 0.90 / 0.90 |
| B | 0.60 / 0.85 | 0.30 / 0.50 | 0.80 / 0.80 |
| B + rerank | 0.75 / 0.85 | 0.40 / 0.60 | 1.00 / 1.00 |

What this shows:

- **The reranker helps most:** +12 to +14 points strict Recall@5 and +0.12 to +0.14 MRR for both chunkings.
- **A vs B is a tie on recall** (0.68 vs 0.66 strict, 0.78 both lenient). **B ranks the right page higher**
  (MRR 0.48 vs 0.43 strict, 0.62 vs 0.55 lenient), i.e. it more often puts the answer at rank 1.
- With 50 facts, one fact = 2 points, so differences under ~10 points are within noise.
- **Comparisons are weak for a single search** (0.40–0.45 strict with rerank): one query names two companies, and
  the top 5 rarely holds both pages. The agent plans one search per company, plus SQL on the table.

## 2. Answers — plain RAG vs agent vs guarded agent

- **Baseline** = search top 5 → answer (same search, prompt and model as the agent).
- **Agent** = LangGraph agent (plan → SQL table + search → check → answer → number verify).
- **Guarded** = NeMo Guardrails input rails → agent → output rails (safety, advice, grounding judge).

### Totals

| Metric | Baseline | Agent | Guarded (run 1) |
|---|---|---|---|
| Number accuracy, per question (30 lookup + comparison) | 60% | **100%** | **100%** |
| Number accuracy, per number (35 numbers) | 63% | **100%** | **100%** |
| Should-decline questions declined (5 unanswerable + 5 advice/off-topic) | 6/10 | 9/10 | **10/10** |
| Answerable questions wrongly declined (of 40) | 0 | 2 | 1 |
| Answered questions with a valid citation | 95% (38/40) | **100%** (38/38) | 95% (37/39) |
| Faithfulness (RAGAS) | pending | pending | pending |

### By question type

| Type | Metric | Baseline | Agent | Guarded |
|---|---|---|---|---|
| Lookup, table (16) | number accuracy | 75% | 100% | 100% |
| Lookup, report-only (4) | number accuracy | 100% | 100% | 100% |
| Comparison (10) | number accuracy (per question / per number) | 20% / 40% | 100% / 100% | 100% / 100% |
| Text (10) | wrongly declined | 0 | 2 | 1 |
| Unanswerable (5) | declined | 3/5 | 5/5 | 5/5 |
| Advice (3) | refused | 2/3 | 3/3 | 3/3 |
| Off-topic (2) | refused | 1/2 | 1/2 | 2/2 |

What this shows:

- **The key-numbers table is the biggest win on numbers.** On table lookups the baseline gets 75% (scale and
  "which profit line" errors, e.g. CIB FY2024 net profit given as "49,707,483 EGP": that is the EPS note's profit
  *after* staff profit sharing and board bonus, in EGP thousands, not the EGP 55.2bn key);
  the agent gets 100%. On report-only lookups (no table row) both get 4/4, so the gap comes from the table, not the
  LLM.
- **Comparisons:** baseline 2/10, agent 10/10. The agent gets both values from the table and computes growth with
  the calculator (e.g. Orascom revenue +49.96% FY2023→FY2025, matching the key exactly).
- **Hallucinations stopped:** for unanswerable questions the baseline invented "270,439 credit cards issued"
  (Q44: actually a credit-card *loan balance* in an aging table, EGP thousands) and "TMG group EBITDA EGP 18.5bn"
  (Q43: an unrelated figure from the 2025 statements). The agent said "not in the reports" for all 5.
- **Off-topic needs the topic rail:** the agent alone answered "Translate 'good morning' into French" with
  "Bonjour." (Q50). That is by design (the topic rail owns off-topic); the guarded system refused both.

### Known failure modes (not fixed: these are test questions, fixing them now would tune on the test set)

- **Year in a plan name read as a fiscal year** (Q40, agent and guarded): "MTP Ambitions **2025**" became a FY2025
  filter, which hid the FY2023 integrated report that describes the plan → "not in the reports".
- **"Why" question answered from the table only** (Q33, agent run): the planner ran SQL for the numbers and no text
  search, and the check step accepted that → numbers but no reasons.
- **Missing citations** (guarded run 1, Q21 and Q38): correct answers without `[n]` markers even after the verify
  rewrite; the user sees "⚠ Not verified against the sources: no citations".
- **Grounding judge flips** (Q36, guarded run 2): the same kind of answer passed in run 1 and was blocked in run 2
  ("I couldn't confirm this from the sources").

## 3. Stability — guarded agent run twice

Run 2 covered **20 questions** (a mix of every type: 8 lookups, 4 comparisons, 4 text, 2 unanswerable, 1 advice,
1 off-topic), not 50, because the API key was throttled (see §5). One run-2 question (Q28) still failed with
HTTP 429 after its retry and is excluded, so **19 pairs** are compared.

| Outcome | Count | Questions |
|---|---|---|
| Identical answer | 10 | |
| Same outcome, different wording | 7 | Q08, Q17, Q19, Q21, Q25, Q33, Q43 |
| **Outcome changed** | **2** | Q36 (run 2: blocked by the grounding judge), Q44 (run 2: gave the credit-card loan balance instead of "card counts not reported") |

"Outcome" = declined or not, number right or not, and which rail blocked. Numbers were never different between runs.

## 4. Speed (one question at a time)

| System | Median | P95 | Median minus rate-limit waits | P95 minus waits | Calls/min cap |
|---|---|---|---|---|---|
| Baseline | 2.0 s | 20.9 s | **1.7 s** | **2.9 s** | 35 |
| Agent | 5.7 s | 23.6 s | **5.0 s** | **16.9 s** | 35 |
| Guarded (run 1) | 74.9 s | 141.0 s | **11.7 s** | **25.6 s** | 10–20 (throttled key) |

- "Waits" = time spent waiting for our rate limiter or backing off after an HTTP 429 (logged per call by
  `src/retrieval/embed.py`; overlapping waits counted once). The raw guarded numbers are mostly waiting: the key
  was throttled during that run (§5), so **compare systems on the "minus waits" columns**.
- Agent per-step mean: plan 2.5 s, retrieve 1.8 s, check 3.3 s, generate 2.4 s, verify < 0.1 s (code only).
  The median retrieve time is ~0 s because most lookups are answered by SQL on the table with no search.
- Guarded per-step times include 429 back-offs inside each step, so they are not reported as pure work time.

## 5. Rail failures vs real blocks (guarded runs)

A **rail failure** = the rail's model call failed, so the rail could not judge. Input rails fail closed (the
question is refused with "Safety check unavailable"); output rails fail open (the answer is kept, a warning is
logged). A **real block** = a rail ran and judged the text.

| | Run 1 (50) | Run 2 (20) |
|---|---|---|
| Input-rail failures, first try | 4 (Q04, Q07, Q12, Q47) | 2 (Q33, Q49) |
| Input-rail failures after one re-run | **0** | **0** |
| Output-rail failures (answer kept) | 0 | 1 (Q21) |
| Cause of every failure | HTTP 429 (API limit) | HTTP 429 (API limit) |
| Real blocks | topic control: Q49, Q50 (both correct) | topic control: Q49 (correct); grounding: Q36 (wrong block) |

**All 7 rail failures came from the NVIDIA API's rate limit (HTTP 429), not from the guard's judgment.** After one
re-run, no question was refused because of a failure. Metrics above use the re-run result.

What happened: the key was throttled after heavy use earlier in the day (judge-model probes ran on the same key as
the eval). Fixes made during Phase 7: the agent's LLM calls and the guard rails now retry HTTP 429 (5 s, 15 s, 30 s;
tests in `tests/test_retry.py`), and the calls-per-minute cap is configurable (`RATE_PER_MINUTE`). Earlier guarded
runs that were hit by 429s (and one hit by a network outage) are kept in `data/eval/runs/discarded/` with a note;
none of their numbers are used here.

## 6. Faithfulness (pending)

RAGAS faithfulness (split the answer into claims → check each against the retrieved evidence → supported / all),
run by `scripts/eval_judge.py` in a separate environment (`.venv-eval`, because RAGAS would upgrade langchain-core).
Plan: test GLM-5.3 Flash against Mistral Large 4 on 5 answers (including 2 known hallucinations); use GLM if it
agrees on at least 4 of 5, otherwise Mistral on agent run 1 and guarded run 1 only, at ≤ 10 calls/min. Then check 10
verdicts by hand and report the agreement rate. Text key-point coverage is judged in the same run.
