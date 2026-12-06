"""Embedding client for NVIDIA's hosted Nemotron embedder: batching, rate limiting, retries.

Why not the langchain wrapper? We need control over two things it hides:
- pacing: the free API allows ~40 requests/min and sends no rate-limit headers, so we pace ourselves;
- input_type: Nemotron is an *asymmetric* embedder. Chunks are embedded as "passage" and questions
  as "query"; it was trained to pull a query close to the passages that answer it.
"""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np
import requests

from src import config

URL = "https://integrate.api.nvidia.com/v1/embeddings"
MAX_PER_MINUTE = 35          # stay under the ~40/min limit
MAX_RETRIES = 6


class RateLimiter:
    """Sliding window: never more than `per_minute` calls in any 60-second window.

    Thread-safe: the lock makes "count recent calls, then claim a slot" one atomic step, so two
    threads can't both grab the last free slot (a race condition).
    """

    def __init__(self, per_minute: int = MAX_PER_MINUTE):
        self.per_minute = per_minute
        self.calls: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            while self.calls and now - self.calls[0] > 60:
                self.calls.popleft()
            if len(self.calls) >= self.per_minute:
                time.sleep(60 - (now - self.calls[0]) + 0.1)
            self.calls.append(time.monotonic())


_limiter = RateLimiter()


class ContentFiltered(Exception):
    """The hosted API's content-safety screen rejected the input (HTTP 422).

    False positives happen on ordinary accounting text ("bankruptcy", "enforcement activities",
    "breach of contract" in IFRS credit-risk notes). One flagged text rejects the whole batch.
    """


def context_header(chunk: dict) -> str:
    """'Orascom Construction (ORAS) | FY2024 | earnings release | p.3 | Section: HIGHLIGHTS'

    A table chunk like '| Revenue | 3,254.9 |' never says which company or year it's from.
    Putting that in front of the text puts it into the vector too. Same header for A and B.
    """
    pages = (f"p.{chunk['page_start']}" if chunk["page_start"] == chunk["page_end"]
             else f"pp.{chunk['page_start']}-{chunk['page_end']}")
    parts = [f"{chunk['company']} ({chunk['ticker']})", f"FY{chunk['year']}",
             chunk["doc_type"].replace("_", " "), pages]
    if chunk.get("section"):
        parts.append(f"Section: {chunk['section']}")
    return " | ".join(parts)


def text_for_embedding(chunk: dict) -> str:
    return context_header(chunk) + "\n\n" + chunk["text"]


def embed(texts: list[str], input_type: str = "passage") -> np.ndarray:
    """Embed a batch of texts -> float32 array (n, 2048). Retries on 429 / 5xx / network errors."""
    body = {"model": config.EMBED_MODEL, "input": texts, "input_type": input_type,
            "encoding_format": "float", "truncate": "END"}
    headers = {"Authorization": f"Bearer {config.NVIDIA_API_KEY}"}
    for attempt in range(MAX_RETRIES):
        _limiter.wait()
        try:
            r = requests.post(URL, json=body, headers=headers, timeout=120)
        except requests.RequestException as e:
            err = f"network: {e}"
        else:
            if r.status_code == 200:
                data = sorted(r.json()["data"], key=lambda d: d["index"])
                return np.asarray([d["embedding"] for d in data], dtype=np.float32)
            if r.status_code == 422 and "safety" in r.text.lower():
                raise ContentFiltered(r.text[:200])
            if r.status_code not in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}: {r.text[:300]}", response=r)
            err = f"HTTP {r.status_code}"
            if r.headers.get("Retry-After", "").isdigit():
                time.sleep(int(r.headers["Retry-After"]))
                continue
        backoff = min(2 ** attempt * 5, 120)  # 5s, 10s, 20s, 40s, 80s, 120s
        print(f"    {err} -> retry {attempt + 1}/{MAX_RETRIES} in {backoff}s", flush=True)
        time.sleep(backoff)
    raise RuntimeError(f"embedding failed after {MAX_RETRIES} retries")


def embed_robust(texts: list[str]) -> tuple[np.ndarray, list[str]]:
    """Embed passages; survive content-filter false positives.

    Returns (vectors, status) where status[i] is "ok", "split" (embedded as the average of its
    two halves) or "skipped" (vector row is all zeros; still findable through BM25).
    Strategy: try the whole batch -> if rejected, bisect to isolate the flagged text(s).
    """
    try:
        return embed(texts), ["ok"] * len(texts)
    except ContentFiltered:
        pass
    if len(texts) > 1:
        mid = len(texts) // 2
        v1, s1 = embed_robust(texts[:mid])
        v2, s2 = embed_robust(texts[mid:])
        return np.vstack([v1, v2]), s1 + s2

    # a single flagged text: embed its halves separately and average the vectors that pass
    head, _, body = texts[0].partition("\n\n")          # keep the context header on both halves
    cut = body.rfind(" ", 0, len(body) // 2) + 1 or len(body) // 2
    halves = []
    for half in (f"{head}\n\n{body[:cut]}", f"{head}\n\n{body[cut:]}"):
        try:
            halves.append(embed([half])[0])
        except ContentFiltered:
            pass
    if halves:
        v = np.mean(halves, axis=0)
        return (v / np.linalg.norm(v))[None, :].astype(np.float32), ["split"]
    return np.zeros((1, 2048), dtype=np.float32), ["skipped"]


def embed_query(question: str) -> np.ndarray:
    return embed([question], input_type="query")[0]
