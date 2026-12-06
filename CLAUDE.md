# EGX Report Analyst — project context for Claude Code

Agentic RAG analyst that answers questions about 11 EGX-listed (Egyptian Exchange) companies
from their official English reports (FY2023–FY2025), with exact numbers and page-level citations.
Portfolio project for Menna's CV (AI/ML engineer roles; NVIDIA NCP-AAI certified, Nov 2026).

Plan doc (phases, data table, eval plan, progress log): https://claude.ai/artifact/CgUmsWZkxJ7Tzs9WTt6fgd
Repo: https://github.com/mennaazazyy/egx-report-analyst

## Status (Dec 6, 2026)
- Phase 0 — data check: DONE. 58 usable English PDFs, ~3,900 pages, 11 companies. See data/manifest.csv.
- Phase 1 — setup: DONE. venv, Qdrant in Docker, Nemotron 3.5 models, smoke test 5/5, pushed to GitHub.
- Phase 2 — ingestion + chunking: DONE. 3,539 pages parsed (PyMuPDF; tables via find_tables(), which beat
  pdfplumber on these PDFs). A fixed 512/64 = 5,393 chunks; B structure-aware = 9,171 chunks (3,013 tables).
  Run: python scripts/build_chunks.py (reuses data/processed/pages.jsonl; --reparse takes ~11 min).
- Phase 3 — retrieval: DONE. Qdrant egx_A (5,393 pts) / egx_B (9,169 pts) + BM25 -> RRF -> rerank top 20 -> 5.
  src/retrieval/search.py: search(query, strategy, k, mode=hybrid|vector|bm25, use_rerank, ticker, year, doc_type).
  Rebuild: scripts/embed_chunks.py (resumable, ~30 min, shards in data/processed/emb/) -> scripts/index_qdrant.py.
  Sanity check (scripts/try_search.py): gold page in top 5 for 5/5 questions on A and B (smoke test, not a metric).
- Phase 4 — key-numbers table: IN PROGRESS. LLM drafts done (data/financials_draft.csv: 213 targets,
  178 drafted, 126 pass auto-checks). Risk-based review (scripts/plan_review.py -> data/review_plan.csv):
  Ultra 550B second-checks passed rows (FY column, full year, + its value must match the claim).
  Groups: failed_autocheck 52, flagged_second_check 3, random_sample 30 (seed 42), auto_verified 93, not_found 35.
  Review: every drafted row now has a page-image check. Menna answered 54 rows + checked Claude's first 47 flags
  (agreed with 37/39 of Claude's "wrong" calls). Claude (data/claude_review.csv, reviewer=claude) reviewed the rest,
  incl. all 93 auto_verified rows: 69 correct, 13 wrong_value, 8 wrong_unit, 3 needs_human. Human answers override.
  Measured: auto_verified 76.7% (69/90) vs 86.7% estimated from the sample (inside its 70-95% CI);
  LLM accuracy over all drafts 60.0% measured (105/175) vs 65.5% stratified estimate. Errors: scale (L.E./thousands),
  total vs attributable profit, standalone vs consolidated (MASR 2024, CIEB), NCI/segment columns.
  Sanity check src/financials/checks.py: flags >10x jumps between consecutive years (jump_flag column) -> now 0.
  Build: scripts/build_financials_db.py -> data/financials.csv (166 rows; verification = human | claude) + .db +
  extraction_accuracy.json. Known false alarm: TMGH 2023 net profit p.7 is a scanned page.
  NEXT: Menna runs scripts/review_financials.py --claude-flags (24 left: 3 needs_human + 21 wrong), rebuild, Phase 5.
  Definitions decided: total_equity incl. NCI; net profit = attributable; consolidated statements (FAIT: bank-only,
  the only ones we have); CIB revenue = net operating income; CIEB revenue = segment-note total.

## Phase 2 notes (done)
- src/ingest/parse.py -> pages of heading/text/table elements; src/ingest/chunk.py -> chunk_fixed / chunk_structure.
- Both strategies share the same parsed pages, so eval differences come from chunking alone.
- B chunks never cross a page; A chunks may (page_start/page_end). Eval gold labels = (source_file, page).
- Known limit: ~2% of tables are wide layouts PyMuPDF merges into few cells -> token-cut fallback.
- Translation-disclaimer boilerplate removed via BOILERPLATE regex in parse.py (applied to the cache too).

## Phases still to do
3. Retrieval: embed into Qdrant + BM25 alongside, hybrid merge, rerank top 20 -> top 5, metadata filters (company/year).
4. Key-numbers table: data/financials.csv built by hand from earnings releases (revenue, net profit, total assets,
   ROE, sector KPIs) — each row keeps source doc + page. Loaded into SQLite/Postgres.
5. Agent (LangGraph): plan -> tools (search_reports, query_financials read-only SQL, calculate) -> evaluate context
   -> re-search (max 2) -> generate with citations -> verify numbers against sources.
6. Guardrails (NeMo Guardrails): no investment advice, stay on topic, no unsupported numbers.
7. Evaluation: 50 hand-checked questions (20 lookups, 10 comparisons, 10 text, 5 unanswerable, 5 refusals).
   Metrics: Recall@5, MRR, number accuracy, RAGAS faithfulness, refusal accuracy, P95 latency.
   Experiments: chunking A vs B, with/without reranker, plain RAG vs agent.
8. FastAPI + Streamlit + Docker Compose, README with architecture + results table, demo GIF/video.

## Stack and models (all via NVIDIA API, key in .env)
| Job | Model | Notes |
|---|---|---|
| Embeddings | nvidia/nemotron-3.5-embed-1b | 2048 dims, via langchain_nvidia_ai_endpoints.NVIDIAEmbeddings |
| Reranker | nvidia/nemotron-3.5-rerank-1b | NOT supported by the langchain lib yet -> use src/retrieval/rerank.py (requests, ai.api.nvidia.com) |
| LLM | nvidia/nemotron-3.5-lightning-30b-a3b | backup: nvidia/nemotron-3-ultra-550b-a55b |
Vector DB: Qdrant (docker compose up -d, port 6333). Settings: src/config.py reads .env.

## Gotchas learned the hard way
- NVIDIA retires hosted models often (nv-embedqa-e5-v5, Llama 3.1/3.3 etc. return 410 Gone).
  The langchain lib's model list is stale. Truth = https://integrate.api.nvidia.com/v1/models.
  If a model breaks: run `python scripts/pick_models.py` (reads live list, tests, writes .env).
- python.org Python on this Mac has no SSL certs for urllib -> use `requests` (certifi) for HTTP.
- Use `max_completion_tokens`, not `max_tokens`, with ChatNVIDIA.
- NVIDIA embeddings API: HTTP 422 "content safety screening" false positives on IFRS credit-risk notes.
  src/retrieval/embed.py embed_robust() bisects the batch, embeds flagged chunks as 2 averaged halves, else skips.
  Result: A 11 split / 0 skipped; B 8 split / 2 skipped (ETEL slides). Log: data/processed/emb/<A|B>/flagged.json.
- Embeddings API sends no rate-limit headers; we self-pace at 35 req/min. 100 chunks/call works.
- Nemotron's tokenizer counts ~1.4x more tokens than tiktoken cl100k (our n_tokens is an estimate).
- qdrant-client 1.20 removed .search() -> use .query_points().
- ChatNVIDIA default HTTP timeout is 60s; Ultra (reasoning) needs more on dense pages -> pass timeout=300.
- The rate limiter in src/retrieval/embed.py is shared by embed/rerank/LLM calls and is thread-safe (lock).
- The LLM (nemotron-3.5-lightning) is a reasoning model: with a small max_completion_tokens it spends everything
  on reasoning and returns ''. Disable with model_kwargs={"chat_template_kwargs": {"enable_thinking": False}}
  (a "/no_think" system prompt does NOT work).
- Egyptian pound appears as EGP, LE and L.E. in the reports.
- Embeddings: chunks as input_type="passage", questions as "query" (asymmetric model). Context header
  "Company (TICKER) | FYyyyy | doc type | p.N | Section: ..." is prepended for embedding, BM25 and rerank.
- CIB's site blocks scripted downloads; CIB PDFs were downloaded by hand. Juhayna links are dead (dropped).
- Excluded files: EFIH 2023/2024 financial statements (scanned), EFIH 2025 annual report (Arabic).
- data/raw/ (PDFs), .env and .env.* are gitignored — never commit them.

## Data
data/raw/<TICKER>/<year>_<doc_type>.pdf. doc_type in {annual_report, earnings_release, presentation,
financial_statements, integrated_report}. Tickers: COMI (CIB), HRHO (EFG Holding), ORAS (Orascom Construction),
MASR (Madinet Masr), GBCO (GB Corp), FAIT (Faisal Islamic Bank), EFIH (e-finance), ETEL (Telecom Egypt),
ISPH (Ibnsina Pharma), TMGH (Talaat Moustafa), CIEB (Credit Agricole Egypt).
scripts/check_pdfs.py rebuilds data/manifest.csv (pages, chars/page, scanned/Arabic flags).

## How to run
source .venv/bin/activate        # Python 3.13 venv
docker compose up -d             # Qdrant
python scripts/smoke_test.py     # expects 5/5

## Working with Menna
- Direct and brief. Act rather than ask lots of questions; one question at a time if needed.
- Explain new concepts simply and slowly (analogies help); she wants to understand every step well enough
  to explain it in interviews.
- She likes ready-to-paste notes blocks for her notebook.
- Back up a file before editing anything that isn't tracked in git (e.g. .env).
- Results on the CV must be real measured numbers — never invent metrics.
- After each phase: commit with a clear message, and suggest updating the progress log in the plan doc.
