"""Phase 3, step 2: load saved embedding shards + chunk metadata into Qdrant (no API calls).

    python scripts/index_qdrant.py            # both strategies, recreates egx_A / egx_B
    python scripts/index_qdrant.py --strategy B
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED, QDRANT_URL  # noqa: E402

DIM = 2048
UPSERT_BATCH = 256


def collection_name(strategy: str) -> str:
    return f"egx_{strategy}"


def point_id(chunk_id: str) -> str:
    """Same chunk_id -> same UUID every time, so re-indexing overwrites instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def load_vectors(strategy: str) -> dict[str, np.ndarray]:
    vecs = {}
    for p in sorted((DATA_PROCESSED / "emb" / strategy).glob("batch_?????.npz")):
        d = np.load(p)
        status = d["status"].tolist() if "status" in d else ["ok"] * len(d["ids"])
        vecs.update((i, v) for i, v, s in zip(d["ids"].tolist(), d["vectors"], status) if s != "skipped")
    return vecs


def run(client: QdrantClient, strategy: str) -> None:
    with (DATA_PROCESSED / f"chunks_{strategy}.jsonl").open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    vecs = load_vectors(strategy)
    flagged_path = DATA_PROCESSED / "emb" / strategy / "flagged.json"
    skipped = {i for i, s in json.loads(flagged_path.read_text()).items() if s == "skipped"} \
        if flagged_path.exists() else set()
    missing = [c["chunk_id"] for c in chunks if c["chunk_id"] not in vecs and c["chunk_id"] not in skipped]
    if missing:
        sys.exit(f"[{strategy}] {len(missing)} chunks have no vector yet -> run scripts/embed_chunks.py first")
    if skipped:
        print(f"[{strategy}] {len(skipped)} chunks skipped by the content filter (BM25 still covers them)")
    chunks = [c for c in chunks if c["chunk_id"] in vecs]

    name = collection_name(strategy)
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    # payload indexes = fast filtering by company / year / doc type
    for field, schema in [("ticker", models.PayloadSchemaType.KEYWORD),
                          ("year", models.PayloadSchemaType.INTEGER),
                          ("doc_type", models.PayloadSchemaType.KEYWORD)]:
        client.create_payload_index(name, field, field_schema=schema)

    for i in range(0, len(chunks), UPSERT_BATCH):
        batch = chunks[i:i + UPSERT_BATCH]
        client.upsert(name, points=[
            models.PointStruct(id=point_id(c["chunk_id"]), vector=vecs[c["chunk_id"]].tolist(), payload=c)
            for c in batch
        ])
    count = client.count(name, exact=True).count
    print(f"[{strategy}] {name}: {count:,} points (expected {len(chunks):,})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["A", "B"], nargs="*", default=["A", "B"])
    client = QdrantClient(url=QDRANT_URL, timeout=120)
    for s in ap.parse_args().strategy:
        run(client, s)


if __name__ == "__main__":
    main()
