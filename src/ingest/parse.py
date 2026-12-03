"""Step 1 of ingestion: turn a PDF into pages of ordered elements (heading / text / table).

Why PyMuPDF for everything:
- page.find_tables() keeps a table row together ("Due from banks | 16 | 38,702,153 | 20,765,104").
  Plain get_text() splits that row into 4 lines and the numbers lose their labels.
- Text "blocks" are paragraphs inside one column, so two-column layouts don't get interleaved.
"""
from __future__ import annotations

import re
from collections import Counter

import pymupdf

MIN_PAGE_CHARS = 20          # pages with less text than this are image-only -> skipped
HEADING_SIZE_RATIO = 1.25    # a line is a heading if its font is >= 1.25x the body font
HEADING_MAX_WORDS = 14
REPEAT_PAGE_SHARE = 0.4      # a line on >40% of pages is a running header/footer -> dropped

_NUM_ONLY = re.compile(r"^[\s\-–\d.,%()|/]*$")

# Known boilerplate that appears on too few pages to be caught as a running header.
# Variants seen: "Translation From Orginally Issued In Arabic" (sic), "Translation of consolidated
# financial statements originally issued in Arabic", and split header fragments.
BOILERPLATE = re.compile(
    r"(?:translation\s+(?:of|from)\s+(?:consolidated\s+)?(?:financial\s+statements\s+)?)?"
    r"or\w*\s+issued\s+in\s+arabic"
    r"|translation\s+of\s+financial\s+statements",
    re.I,
)


def drop_boilerplate(pages: list[dict]) -> list[dict]:
    """Remove known boilerplate text from parsed pages (works on the pages.jsonl cache too)."""
    for p in pages:
        for e in p["elements"]:
            if e["type"] != "table":
                e["text"] = re.sub(r"\s{2,}", " ", BOILERPLATE.sub("", e["text"])).strip()
        p["elements"] = [e for e in p["elements"] if e["text"]]
    return pages


def _clean(s: str) -> str:
    s = s.replace("­", "")                       # soft hyphen
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)            # "transfor-\nmation" -> "transformation"
    s = re.sub(r"\s*\n\s*", " ", s)
    return re.sub(r"[ \t]+", " ", s).strip()


def _table_to_markdown(rows: list[list]) -> str:
    grid = [[_clean(str(c)) if c is not None else "" for c in r] for r in rows]
    grid = [r for r in grid if any(r)]
    if not grid:
        return ""
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]
    # Drop only columns that are empty in EVERY row (layout spacers). Dropping individual empty
    # cells would shift numbers into the wrong column (e.g. a margin % under the wrong year).
    keep = [j for j in range(width) if any(r[j] for r in grid)]
    return "\n".join("| " + " | ".join(r[j] for j in keep) + " |" for r in grid)


def _norm(s: str) -> str:
    """Normalised form used to spot running headers/footers ('Page 3' == 'Page 4')."""
    return re.sub(r"[\W\d_]+", "", s.lower())


def _is_real_table(rows: list[list]) -> bool:
    """find_tables sometimes boxes up a prose layout. Keep it only if it looks like data."""
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return False
    cells = [str(c) for r in rows for c in r if c not in (None, "")]
    if not cells:
        return False
    numeric = sum(bool(re.search(r"\d", c)) for c in cells)
    long_text = sum(len(c) > 200 for c in cells)
    return numeric / len(cells) >= 0.2 and long_text / len(cells) < 0.3


def _overlap(a, b) -> float:
    """Share of rect a that lies inside rect b."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) or 1
    return (x1 - x0) * (y1 - y0) / area


def _body_font_size(doc) -> float:
    """Most common font size by character count = the body text size."""
    sizes = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for s in line["spans"]:
                    sizes[round(s["size"])] += len(s["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _page_elements(page, body_size: float) -> list[dict]:
    """Elements of one page in reading order: [{'type','text','y'}]."""
    elements = []

    # 1) tables
    table_boxes = []
    try:
        found = page.find_tables().tables
    except Exception:
        found = []
    for t in found:
        rows = t.extract()
        if not _is_real_table(rows):
            continue
        md = _table_to_markdown(rows)
        if md:
            table_boxes.append(tuple(t.bbox))
            elements.append({"type": "table", "text": md, "y": t.bbox[1]})

    # 2) prose blocks outside tables, split into heading / text by font size
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:          # 1 = image block
            continue
        if any(_overlap(b["bbox"], tb) > 0.5 for tb in table_boxes):
            continue
        lines = []
        for line in b["lines"]:
            text = "".join(s["text"] for s in line["spans"])
            if not text.strip():
                continue
            size = max(s["size"] for s in line["spans"] if s["text"].strip())
            lines.append((text, size))
        if not lines:
            continue
        block_text = _clean("\n".join(t for t, _ in lines))
        if not block_text or _NUM_ONLY.match(block_text):     # page numbers, lone stats like "72%"
            continue
        max_size = max(sz for _, sz in lines)
        is_heading = (
            max_size >= body_size * HEADING_SIZE_RATIO
            and len(block_text.split()) <= HEADING_MAX_WORDS
            and sum(ch.isalpha() for ch in block_text) >= 3
        )
        elements.append({"type": "heading" if is_heading else "text", "text": block_text, "y": b["bbox"][1]})

    # PyMuPDF block order follows the authoring order (column by column), which is usually the
    # reading order. Tables are slotted in by vertical position relative to that sequence.
    prose = [e for e in elements if e["type"] != "table"]
    tables = sorted((e for e in elements if e["type"] == "table"), key=lambda e: e["y"])
    ordered = []
    for e in prose:
        while tables and tables[0]["y"] <= e["y"]:
            ordered.append(tables.pop(0))
        ordered.append(e)
    ordered.extend(tables)
    return ordered


def parse_pdf(path: str) -> list[dict]:
    """Return [{'page': 1-based int, 'elements': [...]}] for pages that have text."""
    doc = pymupdf.open(path)
    body = _body_font_size(doc)
    pages = [(i + 1, _page_elements(p, body)) for i, p in enumerate(doc)]

    # drop running headers/footers: same short text on many pages
    if len(pages) >= 5:
        counts = Counter()
        for _, els in pages:
            counts.update({_norm(e["text"]) for e in els if e["type"] != "table" and len(e["text"]) < 120})
        repeated = {t for t, c in counts.items() if t and c / len(pages) > REPEAT_PAGE_SHARE}
        pages = [
            (n, [e for e in els if e["type"] == "table" or _norm(e["text"]) not in repeated])
            for n, els in pages
        ]

    out = []
    for n, els in pages:
        els = drop_boilerplate([{"elements": els}])[0]["elements"]
        if sum(len(e["text"]) for e in els) < MIN_PAGE_CHARS:
            continue
        out.append({"page": n, "elements": [{"type": e["type"], "text": e["text"]} for e in els]})
    return out


def page_to_text(page: dict) -> str:
    """Flatten a parsed page into plain text (headings as '## ...', tables as markdown)."""
    parts = []
    for e in page["elements"]:
        parts.append(f"## {e['text']}" if e["type"] == "heading" else e["text"])
    return "\n\n".join(parts)
