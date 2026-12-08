"""Phase 7 retrieval metrics: Recall@5 and MRR@5 for chunking A vs B, reranker on vs off (hybrid search).

    python scripts/eval_retrieval.py            # -> data/eval/retrieval_results.json + retrieval_hits.jsonl

Query = the question text, no metadata filters (we measure the search itself, not the agent's planner).
Unit = one key FACT: a comparison asks for 2 facts, each scored separately. Text questions: 1 fact (the key page).
A fact is found if one of the top 5 chunks comes from a relevant page (A chunks may span pages:
page_start..page_end counts).

Two definitions of "relevant page":
  strict  : only the answer-key page.
  lenient : the key page + any other page of the SAME company where the fact's number appears on the SAME LINE
            as the metric name, and the number on the page has at least 3 significant digits (so "12%" or "2.1"
            can't match by chance). The same figure is often printed in the release, the annual report and the
            statements; finding any of them is a correct retrieval.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import ROOT  # noqa: E402

EVAL = ROOT / "data" / "eval"
K = 5
CONFIGS = [("A", True), ("A", False), ("B", True), ("B", False)]
MULT = {"units": 1, "thousands": 1e3, "millions": 1e6, "billions": 1e9}
NUM = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?")


def lines_of(page: dict) -> list[str]:
    out = []
    for e in page["elements"]:
        out += (e.get("text") or "").split("\n")
    return out


def sig_digits(token: str) -> int:
    return len(re.sub(r"[^\d]", "", token).lstrip("0"))


def token_matches(token: str, targets: list[float]) -> bool:
    """True if the printed number equals a target once the target is rounded to the token's printed precision."""
    if sig_digits(token) < 3:
        return False
    clean = token.strip("()").replace(",", "")
    try:
        x = abs(float(clean))
    except ValueError:
        return False
    decimals = len(clean.split(".")[1]) if "." in clean else 0
    return any(abs(x - abs(t)) <= 0.5 * 10 ** (-decimals) + 1e-9 for t in targets)


def targets(value: float, scale: str) -> list[float]:
    if scale == "percent":
        return [value]
    units = value * MULT[scale]
    return [units / m for m in MULT.values()]


def relevant_pages(fact: dict, pages_by_ticker: dict) -> tuple[set, set]:
    key = {(fact["source_file"], int(fact["page"]))}
    lenient = key | {(f, int(p)) for f, p in fact.get("also_pages", [])}   # pages where the reports disagree
    if fact.get("value") is None or not fact.get("metric_terms"):
        return key, lenient
    ticker = fact["source_file"].split("/")[2]
    tg, terms = targets(float(fact["value"]), fact["scale"]), [t.lower() for t in fact["metric_terms"]]
    for p in pages_by_ticker.get(ticker, []):
        for line in lines_of(p):
            low = line.lower()
            if any(re.search(rf"\b{re.escape(t)}\b", low) for t in terms) and \
                    any(token_matches(tok, tg) for tok in NUM.findall(line)):
                lenient.add((p["source_file"], int(p["page"])))
                break
    return key, lenient


def first_rank(hits: list[dict], relevant: set) -> int | None:
    for rank, h in enumerate(hits, start=1):
        for pg in range(int(h["page_start"]), int(h["page_end"]) + 1):
            if (h["source_file"], pg) in relevant:
                return rank
    return None


def main() -> None:
    from src.retrieval import embed as emb
    from src.retrieval.search import search
    # A and B use the same embedding model, so embed each question ONCE and reuse the vector in all 4 setups
    # (40 embedding calls instead of 160; the reranker still runs per setup: it sees different candidates)
    vectors, embed_query = {}, emb.embed_query
    emb.embed_query = lambda q: vectors[q] if q in vectors else vectors.setdefault(q, embed_query(q))
    qs = pd.read_csv(EVAL / "questions.csv")
    qs = qs[qs.type.isin(["lookup", "comparison", "text"])]
    pages_by_ticker: dict[str, list] = {}
    for line in open(ROOT / "data" / "processed" / "pages.jsonl"):
        p = json.loads(line)
        pages_by_ticker.setdefault(p["ticker"], []).append(p)

    facts = []
    for q in qs.itertuples():
        for f in json.loads(q.key_facts):
            strict, lenient = relevant_pages(f, pages_by_ticker)
            facts.append({"qid": q.qid, "type": q.type, "question": q.question, "fact": f["label"],
                          "strict": sorted(strict), "lenient": sorted(lenient)})
    print(f"{len(facts)} facts from {len(qs)} questions; lenient adds "
          f"{sum(len(f['lenient']) - len(f['strict']) for f in facts)} pages "
          f"(median {pd.Series([len(f['lenient']) for f in facts]).median():.0f} relevant pages per fact)")

    rows = []
    for strategy, rerank in CONFIGS:
        cache = {}
        for f in facts:
            if f["qid"] not in cache:
                cache[f["qid"]] = search(f["question"], strategy=strategy, k=K, use_rerank=rerank)
            hits = cache[f["qid"]]
            rs = first_rank(hits, {tuple(x) for x in f["strict"]})
            rl = first_rank(hits, {tuple(x) for x in f["lenient"]})
            rows.append({**f, "config": f"{strategy}{'+rerank' if rerank else ''}", "strategy": strategy,
                         "rerank": rerank, "rank_strict": rs, "rank_lenient": rl,
                         "top5": [f"{h['source_file'].split('raw/')[1]} p.{h['page_start']}"
                                  + (f"-{h['page_end']}" if h["page_end"] != h["page_start"] else "") for h in hits]})
        print(f"{strategy} rerank={rerank}: done", flush=True)

    df = pd.DataFrame(rows)
    for kind in ("strict", "lenient"):
        df[f"hit_{kind}"] = df[f"rank_{kind}"].notna()
        df[f"rr_{kind}"] = df[f"rank_{kind}"].apply(lambda r: 0.0 if pd.isna(r) else 1.0 / r)

    def table(g):
        return {"facts": int(len(g)),
                "recall@5_strict": round(g.hit_strict.mean(), 3), "mrr@5_strict": round(g.rr_strict.mean(), 3),
                "recall@5_lenient": round(g.hit_lenient.mean(), 3), "mrr@5_lenient": round(g.rr_lenient.mean(), 3)}

    res = {cfg: {"all": table(g), **{t: table(gt) for t, gt in g.groupby("type")}}
           for cfg, g in df.groupby("config", sort=False)}
    (EVAL / "retrieval_results.json").write_text(json.dumps(res, indent=2))
    with open(EVAL / "retrieval_hits.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    for cfg, r in res.items():
        a = r["all"]
        print(f"{cfg:10s} R@5 strict {a['recall@5_strict']:.2f} lenient {a['recall@5_lenient']:.2f} | "
              f"MRR strict {a['mrr@5_strict']:.2f} lenient {a['mrr@5_lenient']:.2f}")


if __name__ == "__main__":
    main()
