# EGX Report Analyst

An agentic RAG analyst that answers questions about 11 companies listed on the Egyptian Exchange (EGX), using only
their official English reports for FY2023–FY2025. Every number in an answer is cited to a document page and checked
against the source before it is shown.

Built with NVIDIA NIM (Nemotron embeddings, reranker and LLM), Qdrant hybrid search, LangGraph and NeMo Guardrails.

> **Status:** Phases 0–6 done, Phase 7 (evaluation) and Phase 8 (app) in progress. Results are added only
> once measured — see [Evaluation](#evaluation).

<!-- TODO: demo GIF -->

## What it does

- **Exact numbers with page citations:** "CIB's FY2024 net profit attributable to shareholders was EGP 55.2 billion [1]"
  → `[1] COMI/2024_earnings_release.pdf p.1`.
- **Comparisons and calculations:** growth rates and differences are computed by a calculator, not by the LLM.
- **Text questions:** strategy, drivers and risks, answered from the report passages, with citations.
- **Says no when it should:** no investment advice, nothing outside the 11 companies / FY2023–2025, and
  "not in the reports" instead of a guess.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> IR{Input rails<br/>safety · topic}
    IR -- blocked --> R1[Refusal]
    IR --> P[Plan]
    P --> RT[Retrieve<br/>SQL on key-numbers table<br/>+ hybrid search]
    RT --> C{Enough<br/>evidence?}
    C -- no, max 2 rounds --> RT
    C -- yes --> G[Generate<br/>with citations]
    G --> V{Verify numbers<br/>against evidence}
    V -- mismatch, 1 rewrite --> G
    V --> OR{Output rails<br/>safety · advice · grounding}
    OR -- grounding fails, 1 rewrite --> G
    OR --> A[Answer + sources]
```

| Part | What it does | Code |
|---|---|---|
| Ingestion | PyMuPDF text + tables (`find_tables()`), page-level elements | `src/ingest/` |
| Chunking | A: fixed 512/64 tokens · B: structure-aware (tables kept whole, never crosses a page) | `src/ingest/chunk.py` |
| Retrieval | Qdrant vectors + BM25 → reciprocal rank fusion → Nemotron rerank top 20 → 5; filters by company/year/doc type | `src/retrieval/` |
| Key-numbers table | 168 reviewed rows (revenue, net profit, assets, equity, ROE, NPL, CAR, …), each with source page | `data/financials.csv` |
| Agent | LangGraph state machine: plan → retrieve → check → generate → verify | `src/agent/` |
| Guardrails | NeMo Guardrails runs the rails; the agent writes the answers | `src/guardrails/` |
| API / UI | FastAPI `/ask` + Streamlit chat with citations | `src/api/`, `app/` |

**Guardrails are LLM-based.** The NemoGuard safety and topic-control models were not usable on this API key
(404 / HTTP 500 / timeouts), so the input safety, topic and output safety rails are LLM classifiers
(Nemotron Lightning) with fixed prompts. The grounding judge is a different, larger model (Nemotron Ultra) than the
one that writes the answer. Investment-advice detection on the output is a regex in code.

## Evaluation

50 new questions, with answer keys checked against the source pages (10 also spot-checked separately): 20 lookups, 10 comparisons, 10 text, 5 unanswerable, 5 advice/off-topic), with answer
keys from the reviewed key-numbers table or checked page images. Plain RAG vs agent vs guarded agent; chunking A vs B;
reranker on vs off.

<!-- TODO: results table from data/eval/results.md, measured numbers only -->
Results: in progress, see [`data/eval/results.md`](data/eval/results.md).

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # add your NVIDIA API key
bash scripts/download_reports.sh   # downloads the PDFs into data/raw/ (all companies except CIB, see below)
docker compose up -d qdrant        # starts Qdrant
python scripts/smoke_test.py
```

**CIB reports must be downloaded by hand:** CIB's website blocks scripted downloads. Open each link in a browser
and save the file under the name shown:

| Save as | Link |
|---|---|
| `data/raw/COMI/2023_annual_report.pdf` | [CIB Annual Report 2023](https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/annual-reports/2023/cib---ar-2023---final.pdf) |
| `data/raw/COMI/2024_annual_report.pdf` | [CIB Annual Report 2024](https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/annual-reports/2024/cib-ar-2024-final.pdf) |
| `data/raw/COMI/2025_annual_report.pdf` | [CIB Annual Report 2025](https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/annual-reports/2025/cib-ar25----final.pdf) |
| `data/raw/COMI/2024_earnings_release.pdf` | [CIB 4Q24 press release](https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/earning-releases/2024/4q24-press-release.pdf) |
| `data/raw/COMI/2025_earnings_release.pdf` | [CIB 4Q25 press release](https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/earning-releases/2025/4q25-press-release.pdf) |

Build the indexes (once):

```bash
python scripts/build_chunks.py           # parse PDFs -> chunks A and B
python scripts/embed_chunks.py           # Nemotron embeddings (resumable, ~30 min)
python scripts/index_qdrant.py           # load into Qdrant
python scripts/build_financials_db.py    # key-numbers table -> SQLite
```

Ask from the command line:

```bash
python scripts/ask.py --guarded "What was Telecom Egypt's EBITDA in FY2025?"
```

Run the app (API + UI + Qdrant):

```bash
docker compose up -d --build
# UI:  http://localhost:8501
# API: http://localhost:8000/docs
```

## Data

`data/manifest.csv` lists every report used: company, ticker, sector, year, document type, page count and
text-quality check. 58 usable English PDFs, about 3,900 pages. Companies: CIB (COMI), EFG Holding (HRHO),
Orascom Construction (ORAS), Madinet Masr (MASR), GB Corp (GBCO), Faisal Islamic Bank (FAIT), e-finance (EFIH),
Telecom Egypt (ETEL), Ibnsina Pharma (ISPH), Talaat Moustafa Group (TMGH), Credit Agricole Egypt (CIEB).

## Limitations

<!-- TODO: fill from Phase 7 findings -->
- The number check proves a number is in the evidence, not that the sentence uses it with the right meaning.
- Numbers in report text often have no visible scale, so scale errors are only fully caught for table numbers.
- English reports only; scanned pages and Arabic-only reports are excluded.

## Disclaimer

For research and education. Not investment advice.
