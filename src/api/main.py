"""Phase 8: HTTP API around the three systems.

    uvicorn src.api.main:app --port 8000          # docs at http://localhost:8000/docs

POST /ask     {"question": "...", "mode": "guarded" | "agent" | "baseline"} -> answer, sources, flags, timing
GET  /health  is Qdrant reachable, which models are configured (no LLM call)

The endpoints are plain `def`, not `async def`: the systems are blocking code (HTTP calls, NeMo's own event loop),
so FastAPI runs each request in a worker thread instead of blocking the server's event loop.
"""
from __future__ import annotations

import time
import uuid
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import config

app = FastAPI(title="EGX Report Analyst", version="0.8.0",
              description="Answers questions about 11 EGX-listed companies (FY2023-FY2025) with page citations.")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    mode: Literal["guarded", "agent", "baseline"] = "guarded"


class AskResponse(BaseModel):
    id: str
    question: str
    mode: str
    answer: str
    sources: list[str]
    refused: bool
    blocked_by: str | None = None
    warnings: list[str] = []
    numbers_checked: int | None = None
    verified: bool | None = None
    seconds: float


def _answer(question: str, mode: str) -> dict:
    if mode == "guarded":
        from src.guardrails.guard import guarded_answer
        return guarded_answer(question)
    if mode == "agent":
        from src.agent.graph import run
        return run(question)
    from src.agent.baseline import run_baseline
    return run_baseline(question)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    t0 = time.time()
    try:
        out = _answer(req.question.strip(), req.mode)
    except Exception as e:   # upstream API down / rate-limited: say so instead of a bare 500
        raise HTTPException(status_code=503, detail=f"answering failed: {type(e).__name__}: {str(e)[:300]}")
    check = out.get("check") or {}
    return AskResponse(
        id=uuid.uuid4().hex[:12], question=req.question, mode=req.mode,
        answer=out.get("answer", ""), sources=list(out.get("sources") or []),
        refused=bool(out.get("refused")), blocked_by=out.get("blocked_by"),
        warnings=list(out.get("warnings") or []),
        numbers_checked=check.get("numbers_checked"), verified=check.get("ok"),
        seconds=round(time.time() - t0, 2))


@app.get("/health")
def health() -> dict:
    from qdrant_client import QdrantClient
    try:
        cols = [c.name for c in QdrantClient(url=config.QDRANT_URL, timeout=5).get_collections().collections]
        qdrant = {"ok": True, "collections": cols}
    except Exception as e:
        qdrant = {"ok": False, "error": str(e)[:200]}
    return {"status": "ok" if qdrant["ok"] else "degraded", "qdrant": qdrant,
            "models": {"llm": config.LLM_MODEL, "embed": config.EMBED_MODEL, "rerank": config.RERANK_MODEL},
            "api_key_set": bool(config.NVIDIA_API_KEY)}
