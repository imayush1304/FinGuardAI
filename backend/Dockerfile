# FinGuard AI — Lean Production Backend Container (Render / Railway / Docker)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Create non-root runtime user
RUN groupadd -r finguard && useradd -r -g finguard finguard

# Install CPU-only PyTorch first (saves ~1.5 GB & reduces memory footprint)
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"

COPY backend/requirements-cloud.txt ./backend/requirements-cloud.txt
RUN pip install -r ./backend/requirements-cloud.txt

COPY backend/ ./backend/
COPY ml/ ./ml/
COPY data/policies/ ./data/policies/
COPY models/cards/ ./models/cards/
COPY reports/ ./reports/

# Bootstrap lightweight demo artifacts & vector store so fresh cloud deploys work immediately
RUN mkdir -p /app/uploads /app/data/raw /app/data/processed /app/models/artifacts /app/vector_store && \
    python -m ml.src.data.run_phase2 --dataset auto --generate-demo --rows 12000 && \
    python -m ml.src.fraud.run_phase3 && \
    python -m ml.src.nlp.run_phase4 --mode baseline --rows 600 && \
    python -m ml.src.rag.run_phase5 && \
    python -m ml.src.agents.run_phase6 && \
    python -m ml.src.evaluation.run_phase7 && \
    chown -R finguard:finguard /app

USER finguard

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; p=os.environ.get('PORT','8000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/api/v1/health')" || exit 1

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
