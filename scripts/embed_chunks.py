"""Phase 3, step 1: embed chunks -> local shards. Resumable: re-run and it skips finished batches.

    python scripts/embed_chunks.py            # both strategies
    python scripts/embed_chunks.py --strategy B

Each batch of 100 chunks is saved as data/processed/emb/<strategy>/batch_00042.npz
(chunk_ids + vectors) the moment the API returns it. A crash loses at most one batch.
Embedding (slow, rate-limited API) is kept separate from indexing into Qdrant (fast, local),
so Qdrant can be wiped and rebuilt without paying for embeddings again.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED  # noqa: E402
from src.retrieval.embed import embed_robust, text_for_embedding  # noqa: E402

BATCH = 100


def load_chunks(strategy: str) -> list[dict]:
    with (DATA_PROCESSED / f"chunks_{strategy}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def run(strategy: str) -> None:
    chunks = load_chunks(strategy)
    out_dir = DATA_PROCESSED / "emb" / strategy
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("*.tmp.npz"):        # half-written leftovers from a crash
        p.unlink()

    batches = [chunks[i:i + BATCH] for i in range(0, len(chunks), BATCH)]
    todo = []
    for b, batch in enumerate(batches):
        path = out_dir / f"batch_{b:05d}.npz"
        if path.exists():
            saved = np.load(path)["ids"].tolist()
            if saved == [c["chunk_id"] for c in batch]:
                continue                       # done and still matches the chunk file
            path.unlink()                      # chunks changed since -> redo this batch
        todo.append(b)

    print(f"[{strategy}] {len(chunks):,} chunks, {len(batches)} batches, "
          f"{len(batches) - len(todo)} already done, {len(todo)} to go")
    t0 = time.time()
    for n, b in enumerate(todo, 1):
        batch = batches[b]
        vecs, status = embed_robust([text_for_embedding(c) for c in batch])
        for c, s in zip(batch, status):
            if s != "ok":
                print(f"    content filter: {c['chunk_id']} -> {s}", flush=True)
        tmp = out_dir / f"batch_{b:05d}.tmp.npz"
        np.savez(tmp, ids=np.array([c["chunk_id"] for c in batch]), vectors=vecs, status=np.array(status))
        tmp.rename(out_dir / f"batch_{b:05d}.npz")   # atomic: a half-written file never looks "done"
        if n % 10 == 0 or n == len(todo):
            rate = n / (time.time() - t0) * 60
            print(f"  [{strategy}] {n}/{len(todo)} batches ({rate:.0f}/min)", flush=True)

    # drop stale shards if the chunk file got shorter
    for p in out_dir.glob("batch_?????.npz"):
        if int(p.stem.split("_")[1]) >= len(batches):
            p.unlink()

    # summary of content-filter cases across all shards (old shards have no status = all ok)
    flagged = {}
    for p in sorted(out_dir.glob("batch_?????.npz")):
        d = np.load(p)
        if "status" in d:
            flagged.update({i: s for i, s in zip(d["ids"].tolist(), d["status"].tolist()) if s != "ok"})
    (out_dir / "flagged.json").write_text(json.dumps(flagged, indent=1))
    print(f"[{strategy}] done. content-filter cases: "
          f"{sum(s == 'split' for s in flagged.values())} split, {sum(s == 'skipped' for s in flagged.values())} skipped")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["A", "B"], nargs="*", default=["A", "B"])
    for s in ap.parse_args().strategy:
        run(s)


if __name__ == "__main__":
    main()
