"""Phase 0: check every PDF in data/raw and write data/manifest.csv."""
import csv, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SECTOR = {"COMI": "Bank", "HRHO": "Financial services", "ORAS": "Construction",
          "MASR": "Real estate", "GBCO": "Auto / consumer finance", "FAIT": "Bank",
          "EFIH": "Fintech", "ETEL": "Telecom", "ISPH": "Healthcare",
          "TMGH": "Real estate", "CIEB": "Bank", "JUFO": "Consumer"}
AR = re.compile(r"[؀-ۿ]")
LA = re.compile(r"[A-Za-z]")

rows = []
for pdf in sorted(RAW.glob("*/*.pdf")):
    ticker = pdf.parent.name
    m = re.match(r"(\d{4})_(.+)\.pdf$", pdf.name)
    year, dtype = (m.group(1), m.group(2)) if m else ("", "unknown")
    try:
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, timeout=60).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True,
                              text=True, timeout=170, errors="ignore").stdout
    except Exception as e:
        rows.append(dict(ticker=ticker, sector=SECTOR.get(ticker, ""), year=year, doc_type=dtype,
                         pages="", chars_per_page="", empty_pages="", arabic_pct="", status=f"ERROR {e}",
                         file=str(pdf.relative_to(ROOT))))
        continue
    per_page = text.split("\f")[:pages]
    empty = sum(1 for p in per_page if len(p.strip()) < 50)
    chars = sum(len(p.strip()) for p in per_page)
    ar, la = len(AR.findall(text)), len(LA.findall(text))
    arabic_pct = round(100 * ar / max(ar + la, 1))
    cpp = chars // max(pages, 1)
    if cpp < 100 or empty > 0.5 * pages:
        status = "SCANNED - needs OCR"
    elif arabic_pct > 50:
        status = "ARABIC"
    elif empty > 0.15 * pages:
        status = "OK (some image pages)"
    else:
        status = "OK"
    rows.append(dict(ticker=ticker, sector=SECTOR.get(ticker, ""), year=year, doc_type=dtype,
                     pages=pages, chars_per_page=cpp, empty_pages=empty, arabic_pct=arabic_pct,
                     status=status, file=str(pdf.relative_to(ROOT))))
    print(f"{ticker:5} {year} {dtype:21} {pages:4}p {cpp:6} c/p empty={empty:3} ar={arabic_pct:3}%  {status}", flush=True)

with open(ROOT / "data" / "manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"\n{len(rows)} files -> data/manifest.csv")
