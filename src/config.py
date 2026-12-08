"""Central settings, loaded from .env."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# python.org Python on macOS ships without root certificates. `requests` brings its own (certifi), but
# async clients (aiohttp, used by ChatNVIDIA.ainvoke in the guardrails) use the default SSL context,
# which reads SSL_CERT_FILE. Point it at certifi's bundle unless the user set one.
try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
RERANK_MODEL = os.getenv("RERANK_MODEL", "nvidia/nemotron-3.5-rerank-1b")
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MANIFEST = ROOT / "data" / "manifest.csv"
