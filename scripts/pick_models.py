"""Read NVIDIA's LIVE model list, test candidates, save the first working one of each type to .env.
Run from the project root:  python scripts/pick_models.py
"""
import re, sys, warnings
import requests
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, NVIDIARerank, ChatNVIDIA
from langchain_core.documents import Document

KEY = config.NVIDIA_API_KEY
resp = requests.get("https://integrate.api.nvidia.com/v1/models",
                    headers={"Authorization": f"Bearer {KEY}"}, timeout=30)
resp.raise_for_status()
live = sorted(m["id"] for m in resp.json()["data"])
print(f"Live catalog: {len(live)} models\n")
(ROOT / "data" / "live_models.txt").write_text("\n".join(live))

def pick(keywords, prefer):
    found = [m for m in live if any(k in m.lower() for k in keywords)]
    # preferred families first, then the rest
    return sorted(found, key=lambda m: (not any(p in m.lower() for p in prefer), m))

embeds = pick(["embed", "e5", "bge", "arctic"], ["nemotron", "nemoretriever", "nv-embed"])
reranks = ["nvidia/nemotron-3.5-rerank-1b", "nvidia/nemotron-3.5-rerank-8b"]  # served on ai.api.nvidia.com, not in /v1/models
llms = pick(["nemotron", "llama", "qwen", "gpt-oss", "mistral", "deepseek", "kimi", "glm"],
            ["nemotron-3", "nemotron-super", "nemotron-ultra"])
PREFERRED = ["nvidia/nemotron-3.5-lightning-30b-a3b", "nvidia/nemotron-3-ultra-550b-a55b"]
llms = [m for m in PREFERRED if m in live] + [m for m in llms if m not in PREFERRED]
llms = [m for m in llms if "omni" not in m.lower() and not any(x in m.lower() for x in ("embed", "rerank", "reward", "guard", "safety", "vl", "vision", "coder", "code", "ocr", "parse"))]
print("Embedding candidates:", embeds or "none")
print("Rerank candidates:   ", reranks or "none")
print("Chat candidates:     ", llms[:12], "...\n" if len(llms) > 12 else "\n")

def t_embed(m):
    return f"{len(NVIDIAEmbeddings(model=m, api_key=KEY).embed_query('CIB net profit 2025'))} dims"

def t_rerank(m):
    from src.retrieval.rerank import rerank
    top = rerank("What was CIB's net profit?",
                 ["The weather in Cairo is sunny.", "CIB reported net profit of EGP 87 billion."], model=m)
    assert top[0][0] == 1, "ranked the wrong doc first"
    return "ranked correctly"

def t_llm(m):
    out = ChatNVIDIA(model=m, api_key=KEY, max_completion_tokens=400).invoke("Reply with one word: ready")
    return repr(out.content.strip()[:60])

chosen = {}
for var, models, test in [("EMBED_MODEL", embeds, t_embed), ("RERANK_MODEL", reranks, t_rerank), ("LLM_MODEL", llms, t_llm)]:
    for m in models[:8]:
        try:
            print(f"OK    {var:12} {m}: {test(m)}"); chosen[var] = m; break
        except Exception as e:
            print(f"skip  {var:12} {m}: {str(e).splitlines()[0][:100]}")
    else:
        print(f"FAIL  {var}: no candidate worked")

env = ROOT / ".env"; text = env.read_text()
for var, m in chosen.items():
    text = re.sub(rf"^{var}=.*$", f"{var}={m}", text, flags=re.M) if re.search(rf"^{var}=", text, flags=re.M) \
        else text.rstrip("\n") + f"\n{var}={m}\n"
env.write_text(text)
print(f"\nSaved {len(chosen)}/3 models to .env -> now run: python scripts/smoke_test.py")
