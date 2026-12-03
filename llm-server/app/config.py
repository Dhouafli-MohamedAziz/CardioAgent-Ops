"""Environment-driven configuration for the llm-server microservice."""

import os
from functools import lru_cache

from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Runtime settings for sovereign LLM serving."""

    service_name: str = Field(default_factory=lambda: os.getenv("SERVICE_NAME", "llm-server"))
    service_version: str = Field(default_factory=lambda: os.getenv("SERVICE_VERSION", "0.1.0"))
    environment: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    llm_backend: str = Field(default_factory=lambda: os.getenv("LLM_BACKEND", "grounded"))
    default_model: str = Field(
        default_factory=lambda: os.getenv("DEFAULT_MODEL", "cardioagent-qwen-1.5b")
    )
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11435").rstrip("/")
    )
    request_timeout_s: float = Field(
        default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT_S", "60.0")),
        gt=0.0,
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached llm-server settings."""
    return Settings()
