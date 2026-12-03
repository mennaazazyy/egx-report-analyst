"""List the NVIDIA API models available to your key, grouped by type.
Run from the project root:  python scripts/list_models.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, NVIDIARerank, ChatNVIDIA

def names(cls):
    try:
        return sorted({m.id for m in cls.get_available_models(api_key=config.NVIDIA_API_KEY)})
    except Exception as e:
        return [f"ERROR: {e}"]

print("== EMBEDDING models ==")
for n in names(NVIDIAEmbeddings): print("  ", n)
print("\n== RERANK models ==")
for n in names(NVIDIARerank): print("  ", n)
print("\n== CHAT models (filtered: nemotron / llama / qwen / mistral / deepseek) ==")
for n in names(ChatNVIDIA):
    if any(k in n.lower() for k in ("nemotron", "llama", "qwen", "mistral", "deepseek", "gpt-oss")):
        print("  ", n)
