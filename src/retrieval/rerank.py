"""Minimal client for NVIDIA's hosted reranking endpoint (nemotron-3.5-rerank-*)."""
import requests
from src import config

def rerank(query: str, passages: list[str], model: str | None = None, top_n: int | None = None):
    """Return [(index, score), ...] sorted best-first."""
    model = model or config.RERANK_MODEL
    url = f"https://ai.api.nvidia.com/v1/retrieval/{model}/reranking"
    body = {"model": model, "query": {"text": query},
            "passages": [{"text": p} for p in passages], "truncate": "END"}
    r = requests.post(url, json=body, timeout=60,
                      headers={"Authorization": f"Bearer {config.NVIDIA_API_KEY}", "Accept": "application/json"})
    r.raise_for_status()
    data = r.json()
    ranks = data.get("rankings") or data.get("data") or []
    out = sorted(((x["index"], x.get("logit", x.get("score", 0.0))) for x in ranks), key=lambda t: -t[1])
    return out[:top_n] if top_n else out
