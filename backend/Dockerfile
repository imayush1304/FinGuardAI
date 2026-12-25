# FinGuard AI — Backend Production Container
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Create non-root runtime user
RUN groupadd -r finguard && useradd -r -g finguard finguard

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --upgrade pip && pip install -r ./backend/requirements.txt

COPY backend/ ./backend/
COPY ml/ ./ml/
COPY data/policies/ ./data/policies/
COPY models/ ./models/
COPY reports/ ./reports/
COPY vector_store/ ./vector_store/

RUN mkdir -p /app/uploads /app/data/processed && chown -R finguard:finguard /app
USER finguard

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health')" || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
