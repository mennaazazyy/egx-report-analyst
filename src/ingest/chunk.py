"""Steps 2-3 of ingestion: two chunking strategies over the SAME parsed pages.

A) fixed  - 512-token windows, 64-token overlap, blind to structure (the baseline).
B) struct - follows headings, never crosses a page, each table is its own chunk with its caption
            and section; big tables are split by rows with the header row repeated.

Both return dicts with: text, page_start, page_end, section, content_type, n_tokens.
Document metadata (company, year, ...) is added by scripts/build_chunks.py.
"""
from __future__ import annotations

import re

import tiktoken

from src.ingest.parse import page_to_text

ENC = tiktoken.get_encoding("cl100k_base")   # approximation of the embedder's tokenizer

FIXED_SIZE, FIXED_OVERLAP = 512, 64
STRUCT_MAX = 512        # max tokens for a prose chunk
STRUCT_TABLE_MAX = 700  # tables are dense; allow a bit more before splitting by rows
STRUCT_MIN = 40         # prose chunks smaller than this get merged with a neighbour
CAPTION_MAX_WORDS = 40  # short text right before a table = its caption (often holds the units!)


def n_tokens(text: str) -> int:
    return len(ENC.encode(text))


# ---------------------------------------------------------------- A) fixed-size
def chunk_fixed(pages: list[dict], size: int = FIXED_SIZE, overlap: int = FIXED_OVERLAP) -> list[dict]:
    """Slide a token window over the whole document; remember which page each token came from."""
    tokens, token_page = [], []
    for p in pages:
        t = ENC.encode(page_to_text(p) + "\n\n")
        tokens += t
        token_page += [p["page"]] * len(t)

    chunks, step = [], size - overlap
    for start in range(0, max(len(tokens) - overlap, 1), step):
        window = tokens[start:start + size]
        if not window:
            break
        pages_in = token_page[start:start + len(window)]
        chunks.append({
            "text": ENC.decode(window).strip(),
            "page_start": pages_in[0],
            "page_end": pages_in[-1],
            "section": None,
            "content_type": "mixed",
            "n_tokens": len(window),
        })
    return [c for c in chunks if c["text"]]


# ---------------------------------------------------------------- B) structure-aware
def _split_sentences(text: str, max_tokens: int) -> list[str]:
    """Split an over-long paragraph at sentence boundaries."""
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        if cur and n_tokens(cur + " " + s) > max_tokens:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        parts.append(cur)
    # a single "sentence" can still be too long (e.g. a list with no full stops): hard-cut by tokens
    out = []
    for p in parts:
        toks = ENC.encode(p)
        out += [ENC.decode(toks[i:i + max_tokens]) for i in range(0, len(toks), max_tokens)]
    return out


def _table_pieces(table_md: str, prefix: str, max_tokens: int) -> list[str]:
    """Split a markdown table by rows, repeating the header row in every piece."""
    rows = table_md.split("\n")
    header, body = rows[0], rows[1:]
    budget = max_tokens - n_tokens(prefix + header)
    pieces, cur, cur_tok = [], [], 0
    for r in body:
        rt = n_tokens(r) + 1
        if cur and cur_tok + rt > budget:
            pieces.append(cur)
            cur, cur_tok = [], 0
        cur.append(r)
        cur_tok += rt
    if cur or not pieces:
        pieces.append(cur)
    out = []
    for p in pieces:
        text = prefix + "\n".join([header] + p)
        toks = ENC.encode(text)
        if len(toks) <= max_tokens:
            out.append(text)
        else:  # badly extracted wide table: one "row" is huge -> last-resort token cut
            out += [ENC.decode(toks[i:i + max_tokens]) for i in range(0, len(toks), max_tokens)]
    return out


def chunk_structure(pages: list[dict]) -> list[dict]:
    chunks: list[dict] = []
    section = None
    last_was_heading = False

    for p in pages:
        page_no = p["page"]
        page_chunks: list[dict] = []
        buf: list[str] = []

        def head() -> str:
            return f"## {section}\n\n" if section else ""

        def flush():
            if buf:
                body = "\n\n".join(buf)
                page_chunks.append({"text": head() + body, "section": section, "content_type": "text"})
                buf.clear()

        for e in p["elements"]:
            if e["type"] == "heading":
                flush()
                # consecutive headings ("Strategic Direction" then "A Note From Our CEO") -> one path
                section = f"{section} > {e['text']}" if (last_was_heading and section) else e["text"]
                last_was_heading = True
                continue
            last_was_heading = False

            if e["type"] == "table":
                caption = ""
                if buf and len(buf[-1].split()) <= CAPTION_MAX_WORDS:
                    caption = buf.pop() + "\n\n"     # e.g. "Statement of Financial Position (EGP thousands)"
                flush()
                for piece in _table_pieces(e["text"], head() + caption, STRUCT_TABLE_MAX):
                    page_chunks.append({"text": piece, "section": section, "content_type": "table"})
                continue

            # prose
            budget = STRUCT_MAX - n_tokens(head())
            for part in (_split_sentences(e["text"], budget) if n_tokens(e["text"]) > budget else [e["text"]]):
                if buf and n_tokens("\n\n".join(buf + [part])) > budget:
                    flush()
                buf.append(part)
        flush()

        # merge tiny prose chunks ("Total 130,040", "(continued)") into a neighbour on the same page
        merged: list[dict] = []
        carry = ""   # tiny piece waiting to be prepended to the next chunk
        for c in page_chunks:
            if carry:
                c["text"] = carry + "\n\n" + c["text"]
                carry = ""
            prev = merged[-1] if merged else None
            if c["content_type"] == "text" and n_tokens(c["text"]) < STRUCT_MIN:
                if prev:
                    prev["text"] += "\n\n" + c["text"]
                else:
                    carry = c["text"]
                continue
            if (prev and c["content_type"] == "text" and prev["content_type"] == "text"
                    and n_tokens(prev["text"]) < STRUCT_MIN):
                prev["text"] += "\n\n" + c["text"]
                continue
            merged.append(c)
        # the page held nothing but this tiny piece: keep it unless it's a divider page ("04•")
        if carry and n_tokens(carry) >= 15:
            merged.append({"text": carry, "section": section, "content_type": "text"})

        for c in merged:
            c.update(page_start=page_no, page_end=page_no, n_tokens=n_tokens(c["text"]))
            chunks.append(c)
    return chunks
