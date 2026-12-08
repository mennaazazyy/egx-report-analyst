# One image for the API and the UI (same code and dependencies; compose picks the command).
# Data baked in: the chunk files (BM25 is rebuilt from them in memory) and the key-numbers table.
# Vectors live in Qdrant (its own container + volume); the NVIDIA key comes from .env at run time, never the image.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# g++: nemoguardrails depends on annoy, which compiles from source
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY app/ app/
COPY data/financials.csv data/financials.db data/manifest.csv data/
COPY data/processed/chunks_A.jsonl data/processed/chunks_B.jsonl data/processed/

EXPOSE 8000 8501
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
