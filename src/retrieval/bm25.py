"""BM25 keyword search over the same chunks (and the same context headers) as the vector index.

BM25 scores a chunk higher when it contains the query's words, especially RARE words
(a word in every chunk, like "bank", counts little; "NPL" counts a lot), and doesn't let
very long chunks win just by being long. Embeddings are good at meaning; BM25 is good at
exact strings: tickers, line items ("Due from banks"), and numbers ("3,254.9").
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import DATA_PROCESSED
from src.retrieval.embed import text_for_embedding

# numbers stay whole ("3,254.9", "12.5%", "2024"); words keep inner hyphens ("y-o-y")
_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?%?|[a-z]+(?:[-'][a-z]+)*")
_STOP = set("""a an and are as at be by for from has have in is it its of on or that the this
to was were will with what which who how did does do our we their than per""".split())


def tokenize(text: str) -> list[str]:
    return [t.rstrip(",") for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(text_for_embedding(c)) for c in chunks])
        self._ticker = np.array([c["ticker"] for c in chunks])
        self._year = np.array([c["year"] for c in chunks])
        self._doc_type = np.array([c["doc_type"] for c in chunks])

    def search(self, query: str, k: int = 20, ticker: str | None = None,
               year: int | None = None, doc_type: str | None = None) -> list[tuple[dict, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        mask = np.ones(len(self.chunks), dtype=bool)
        if ticker:
            mask &= self._ticker == ticker
        if year:
            mask &= self._year == year
        if doc_type:
            mask &= self._doc_type == doc_type
        scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]


@lru_cache(maxsize=2)
def get_index(strategy: str) -> BM25Index:
    """Built in memory on first use (a few seconds), then reused."""
    with (DATA_PROCESSED / f"chunks_{strategy}.jsonl").open(encoding="utf-8") as fh:
        return BM25Index([json.loads(line) for line in fh])
