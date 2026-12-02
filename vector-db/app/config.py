"""Environment-driven configuration for the vector-db microservice."""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Runtime settings for Qdrant storage, chunking, and embeddings."""

    service_name: str = Field(default_factory=lambda: os.getenv("SERVICE_NAME", "vector-db"))
    service_version: str = Field(default_factory=lambda: os.getenv("SERVICE_VERSION", "0.1.0"))
    environment: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    collection_name: str = Field(
        default_factory=lambda: os.getenv("COLLECTION_NAME", "pcg_guidelines")
    )
    qdrant_path: Path = Field(
        default_factory=lambda: Path(os.getenv("QDRANT_PATH", "./qdrant_storage"))
    )
    docs_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("DOCS_DIR", "../data"))
    )

    embedding_backend: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "hash")
    )
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    embedding_cache_dir: str | None = Field(
        default_factory=lambda: os.getenv("FASTEMBED_CACHE_DIR") or None
    )
    embedding_dim: int = Field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "384")),
        gt=0,
    )

    chunk_size_chars: int = Field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE_CHARS", "500")),
        gt=50,
    )
    chunk_overlap_chars: int = Field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP_CHARS", "80")),
        ge=0,
    )

    default_limit: int = Field(
        default_factory=lambda: int(os.getenv("DEFAULT_LIMIT", "3")),
        ge=1,
        le=50,
    )
    default_score_threshold: float = Field(
        default_factory=lambda: float(os.getenv("DEFAULT_SCORE_THRESHOLD", "0.0")),
        ge=0.0,
        le=1.0,
    )

    # Advanced RAG: parent retrieval + cross-encoder reranking.
    # Defaults keep tests and offline development dependency-free; production
    # values are provided by docker-compose.yml and .env.example.
    parent_retrieval: bool = Field(
        default_factory=lambda: os.getenv("PARENT_RETRIEVAL", "true").lower()
        in {"1", "true", "yes", "on"}
    )
    rerank_enabled: bool = Field(
        default_factory=lambda: os.getenv("RERANK_ENABLED", "false").lower()
        in {"1", "true", "yes", "on"}
    )
    rerank_backend: str = Field(
        default_factory=lambda: os.getenv("RERANK_BACKEND", "fastembed")
    )
    rerank_model: str = Field(
        default_factory=lambda: os.getenv(
            "RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"
        )
    )
    rerank_candidates: int = Field(
        default_factory=lambda: int(os.getenv("RERANK_CANDIDATES", "20")),
        ge=1,
        le=100,
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached vector-db settings."""
    return Settings()
