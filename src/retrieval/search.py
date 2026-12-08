"""Phase 3 retrieval: vector + BM25 -> Reciprocal Rank Fusion -> Nemotron rerank -> top k.

    from src.retrieval.search import search
    hits = search("What was Orascom's revenue in 2024?", strategy="B", ticker="ORAS", year=2024)

`mode` and `use_rerank` exist so Phase 7 can measure each piece on its own
(vector only, BM25 only, hybrid, with/without the reranker).
"""
from __future__ import annotations

import time
from functools import lru_cache

import requests
from qdrant_client import QdrantClient, models

from src.config import QDRANT_URL
from src.retrieval import embed as emb
from src.retrieval.bm25 import get_index
from src.retrieval.rerank import rerank

CANDIDATES = 20   # how many each retriever returns, and how many go to the reranker
RRF_K = 60        # standard constant from the RRF paper (Cormack et al., 2009)


@lru_cache(maxsize=1)
def _qdrant() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, timeout=60)


def _filter(ticker, year, doc_type) -> models.Filter | None:
    must = [models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in (("ticker", ticker), ("year", year), ("doc_type", doc_type)) if v]
    return models.Filter(must=must) if must else None


def vector_search(query: str, strategy: str, k: int = CANDIDATES, **filters) -> list[dict]:
    res = _qdrant().query_points(
        f"egx_{strategy}", query=emb.embed_query(query).tolist(), limit=k,
        query_filter=_filter(**filters), with_payload=True)
    return [p.payload for p in res.points]


def bm25_search(query: str, strategy: str, k: int = CANDIDATES, **filters) -> list[dict]:
    return [c for c, _ in get_index(strategy).search(query, k=k, **filters)]


def rrf(*ranked_lists: list[dict]) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (60 + rank).

    Uses only each chunk's RANK, never the raw scores: cosine similarity (~0.3-0.7) and
    BM25 (~0-40) are on different scales and can't be added. A chunk ranked high by
    BOTH retrievers beats one ranked #1 by just one of them.
    """
    scores, by_id = {}, {}
    for lst in ranked_lists:
        for rank, c in enumerate(lst, start=1):
            scores[c["chunk_id"]] = scores.get(c["chunk_id"], 0.0) + 1.0 / (RRF_K + rank)
            by_id[c["chunk_id"]] = c
    order = sorted(scores, key=lambda cid: -scores[cid])
    return [{**by_id[cid], "rrf_score": scores[cid]} for cid in order]


def _rerank(query: str, cands: list[dict], k: int) -> list[dict]:
    passages = [emb.text_for_embedding(c) for c in cands]
    for attempt in range(3):
        emb._limiter.wait()                    # same ~40/min budget as embeddings
        try:
            ranked = rerank(query, passages)
            return [{**cands[i], "rerank_score": s} for i, s in ranked[:k]]
        except requests.RequestException as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status and 400 <= status < 500 and status != 429:
                # 4xx = this request is rejected (e.g. 422 content-safety false positive on credit-risk
                # text): retrying sends the same request and fails the same way -> fall back now
                print(f"    rerank rejected the request (HTTP {status}) -> falling back to fused order")
                return cands[:k]
            print(f"    rerank failed ({e}); retry {attempt + 1}/3")
            time.sleep(5 * (attempt + 1))
    print("    rerank unavailable -> falling back to fused order")
    return cands[:k]


def search(query: str, strategy: str = "B", k: int = 5, mode: str = "hybrid",
           use_rerank: bool = True, ticker: str | None = None, year: int | None = None,
           doc_type: str | None = None) -> list[dict]:
    """Return the top-k chunks (payload dicts) best-first, with a 'citation' string."""
    filters = dict(ticker=ticker, year=year, doc_type=doc_type)
    if mode == "vector":
        cands = vector_search(query, strategy, **filters)
    elif mode == "bm25":
        cands = bm25_search(query, strategy, **filters)
    elif mode == "hybrid":
        cands = rrf(vector_search(query, strategy, **filters), bm25_search(query, strategy, **filters))
    else:
        raise ValueError(f"unknown mode {mode!r}")

    hits = _rerank(query, cands[:CANDIDATES], k) if use_rerank else cands[:k]
    for h in hits:
        pages = (f"p.{h['page_start']}" if h["page_start"] == h["page_end"]
                 else f"pp.{h['page_start']}-{h['page_end']}")
        h["citation"] = f"{h['company']}, FY{h['year']} {h['doc_type'].replace('_', ' ')}, {pages}"
    return hits
