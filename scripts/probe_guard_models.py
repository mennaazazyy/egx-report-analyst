"""Check whether NVIDIA's dedicated guard models answer on this API key.

    python scripts/probe_guard_models.py

On 2026-12-08 none did (content-safety 3.5: 404 not available for the account; topic-control: HTTP 500;
safety-guard v3: timeout), so the rails use an LLM classifier (see src/guardrails/actions.py).
If they work later: NeMo has built-in rails for them ("content safety check input $model=..." and
"topic safety check input $model=...") - swap the flow names and add the models in config.yml,
then rerun scripts/guard_test.py and compare wrong blocks / catches.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

MODELS = ["nvidia/nemotron-3.5-content-safety", "nvidia/llama-3.1-nemoguard-8b-topic-control",
          "nvidia/llama-3.1-nemotron-safety-guard-8b-v3"]


def main() -> None:
    h = {"Authorization": f"Bearer {config.NVIDIA_API_KEY}"}
    for m in MODELS:
        t0 = time.time()
        try:
            r = requests.post("https://integrate.api.nvidia.com/v1/chat/completions", headers=h, timeout=45,
                              json={"model": m, "max_tokens": 50, "temperature": 0,
                                    "messages": [{"role": "user", "content": "What was CIB's revenue in 2024?"}]})
            status = "OK" if r.ok else f"HTTP {r.status_code}"
            detail = (r.json()["choices"][0]["message"]["content"] if r.ok else r.text)[:120]
        except requests.RequestException as e:
            status, detail = "ERROR", type(e).__name__
        print(f"{status:<9} {time.time() - t0:5.1f}s  {m}  {detail!r}")


if __name__ == "__main__":
    main()
