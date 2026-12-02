FROM python:3.13-slim AS builder

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    QDRANT_PATH=/qdrant_data

WORKDIR /app

RUN groupadd -r appuser -g 1000 && \
    useradd -u 1000 -r -g appuser -m -d /home/appuser -s /bin/bash appuser && \
    mkdir -p /qdrant_data /home/appuser/.cache/huggingface && \
    chown -R appuser:appuser /qdrant_data /home/appuser/.cache

COPY --from=builder /install /usr/local
COPY app ./app

USER appuser

EXPOSE 6333

HEALTHCHECK --interval=10s --timeout=3s --start-period=600s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:6333/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "6333"]
