"""Phase 1 check: NVIDIA key + embeddings + reranker + LLM + Qdrant all work.
Run from the project root:  python scripts/smoke_test.py
"""
import sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

def check(name, fn):
    try:
        print(f"OK    {name}: {fn()}")
        return True
    except Exception as e:
        print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:200]}")
        return False

def key():
    assert config.NVIDIA_API_KEY.startswith("nvapi-"), "NVIDIA_API_KEY missing in .env"
    return "found"

def embed():
    from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
    v = NVIDIAEmbeddings(model=config.EMBED_MODEL, api_key=config.NVIDIA_API_KEY).embed_query("CIB net profit 2025")
    return f"vector of {len(v)} dims ({config.EMBED_MODEL})"

def rerank():
    from src.retrieval.rerank import rerank as rr
    passages = ["The weather in Cairo is sunny.", "CIB reported net profit of EGP 87 billion."]
    top = rr("What was CIB's net profit?", passages, top_n=1)
    return f"top doc = '{passages[top[0][0]][:40]}...' ({config.RERANK_MODEL})"

def llm():
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
    out = ChatNVIDIA(model=config.LLM_MODEL, api_key=config.NVIDIA_API_KEY, max_completion_tokens=300).invoke("Reply with exactly: ready")
    return f"{out.content.strip()[:30]!r} ({config.LLM_MODEL})"

def qdrant():
    from qdrant_client import QdrantClient
    c = QdrantClient(url=config.QDRANT_URL)
    return f"connected, {len(c.get_collections().collections)} collections"

results = [check(n, f) for n, f in
           [("API key", key), ("Embeddings", embed), ("Reranker", rerank), ("LLM", llm), ("Qdrant", qdrant)]]
print(f"\n{sum(results)}/{len(results)} checks passed")
