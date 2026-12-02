FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /mlflow

# Create non-root user and persistent storage directories
RUN groupadd -r mlflow -g 1000 && \
    useradd -u 1000 -r -g mlflow -m -d /home/mlflow -s /bin/bash mlflow && \
    mkdir -p /mlflow/artifacts && \
    chown -R mlflow:mlflow /mlflow

# Install pinned MLflow 2.x version
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Switch to non-root user
USER mlflow

EXPOSE 5000

# Healthcheck using standard library urllib against /health
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" || exit 1

# Start MLflow server with SQLite backend store and HTTP artifact proxy
CMD ["mlflow", "server", \
     "--host", "0.0.0.0", \
     "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--serve-artifacts", \
     "--artifacts-destination", "/mlflow/artifacts"]
