# EGX Report Analyst

An agentic RAG analyst that answers questions about 11 EGX-listed companies from their official English reports (FY2023–FY2025), with exact numbers and page-level citations.

Built with NVIDIA NIM (embeddings, reranker, LLM), Qdrant hybrid search, LangGraph and NeMo Guardrails.

> Work in progress. Architecture, results and demo will be added as phases complete.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your NVIDIA API key
bash scripts/download_reports.sh   # downloads the PDFs into data/raw/
docker compose up -d        # starts Qdrant
python scripts/smoke_test.py
```

## Data

`data/manifest.csv` lists every report used: company, ticker, sector, year, document type, page count and text-quality check.
