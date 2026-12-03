"""Environment-driven configuration for the agent-orchestrator microservice."""

import os
from functools import lru_cache

from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Runtime settings for LangGraph multi-agent orchestration."""

    service_name: str = Field(
        default_factory=lambda: os.getenv("SERVICE_NAME", "agent-orchestrator")
    )
    service_version: str = Field(
        default_factory=lambda: os.getenv("SERVICE_VERSION", "0.1.0")
    )
    environment: str = Field(
        default_factory=lambda: os.getenv("ENVIRONMENT", "development")
    )
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    audio_engine_url: str = Field(
        default_factory=lambda: os.getenv("AUDIO_ENGINE_URL", "http://audio-engine:8002").rstrip("/")
    )
    vector_db_url: str = Field(
        default_factory=lambda: os.getenv("VECTOR_DB_URL", "http://vector-db:6333").rstrip("/")
    )
    llm_server_url: str = Field(
        default_factory=lambda: os.getenv("LLM_SERVER_URL", "http://llm-server:11434").rstrip("/")
    )

    llm_model: str = Field(
        default_factory=lambda: os.getenv("LLM_MODEL", "cardioagent-qwen-1.5b")
    )
    rag_collection: str = Field(
        default_factory=lambda: os.getenv("RAG_COLLECTION", "pcg_guidelines")
    )
    rag_limit: int = Field(
        default_factory=lambda: int(os.getenv("RAG_LIMIT", "3")),
        ge=1,
        le=20,
    )
    rag_score_threshold: float = Field(
        default_factory=lambda: float(os.getenv("RAG_SCORE_THRESHOLD", "0.0")),
        ge=0.0,
        le=1.0,
    )
    request_timeout_s: float = Field(
        default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT_S", "60.0")),
        gt=0.0,
    )
    mlflow_tracking_uri: str = Field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000").rstrip("/")
    )
    mlflow_telemetry_enabled: bool = Field(
        default_factory=lambda: os.getenv("MLFLOW_TELEMETRY_ENABLED", "false").lower()
        in {"1", "true", "yes"}
    )
    langsmith_enabled: bool = Field(
        default_factory=lambda: os.getenv("LANGSMITH_ENABLED", "false").lower()
        in {"1", "true", "yes"}
    )
    langsmith_api_key: str = Field(
        default_factory=lambda: os.getenv("LANGSMITH_API_KEY", "")
    )
    langsmith_endpoint: str = Field(
        default_factory=lambda: os.getenv(
            "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
        ).rstrip("/")
    )
    langsmith_project: str = Field(
        default_factory=lambda: os.getenv(
            "LANGSMITH_PROJECT", "cardioagent-ops"
        )
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached agent-orchestrator settings."""
    return Settings()
