"""Environment-driven configuration for the API Gateway microservice."""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Runtime settings loaded from environment variables with safe defaults."""

    service_name: str = Field(default_factory=lambda: os.getenv("SERVICE_NAME", "api-gateway"))
    service_version: str = Field(default_factory=lambda: os.getenv("SERVICE_VERSION", "0.2.0"))
    environment: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    orchestrator_url: str = Field(
        default_factory=lambda: os.getenv("ORCHESTRATOR_URL", "http://agent-orchestrator:8001").rstrip("/")
    )
    request_timeout_s: float = Field(
        default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT_S", "60.0")),
        gt=0.0,
    )

    max_file_size_bytes: int = Field(
        default_factory=lambda: int(os.getenv("MAX_FILE_SIZE_BYTES", str(10 * 1024 * 1024))),
        gt=0,
    )
    min_audio_duration_s: float = Field(
        default_factory=lambda: float(os.getenv("MIN_AUDIO_DURATION_S", "1.0")),
        ge=0.0,
    )
    max_prompt_length: int = Field(
        default_factory=lambda: int(os.getenv("MAX_PROMPT_LENGTH", "1000")),
        gt=0,
    )

    rate_limit_requests: int = Field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_REQUESTS", "60")),
        gt=0,
    )
    rate_limit_window_s: int = Field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_WINDOW_S", "60")),
        gt=0,
    )

    api_key: str = Field(default_factory=lambda: os.getenv("API_KEY", ""))
    enable_streaming: bool = Field(default_factory=lambda: _env_bool("ENABLE_STREAMING", True))
    benchmark_report_dir: Path = Field(
        default_factory=lambda: Path(
            os.getenv(
                "BENCHMARK_REPORT_DIR",
                "../data/processed/airflow/candidates",
            )
        )
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached gateway settings."""
    return Settings()
