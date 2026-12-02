"""Pydantic v2 request and response schemas for vector-db aligned with docs/CONTRACTS.md."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness probe response payload."""

    status: Literal["ok"]
    service: str
    version: str
    indexed_documents: int = Field(ge=0)


class SearchRequest(BaseModel):
    """Similarity search request matching docs/CONTRACTS.md Section 4."""

    collection_name: str = Field(default="pcg_guidelines", min_length=1)
    query_text: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=3, ge=1, le=50)
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    filter: dict[str, Any] | None = None


class SearchHit(BaseModel):
    """Single retrieved clinical guideline hit."""

    id: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)
    payload: dict[str, Any]


class SearchResponse(BaseModel):
    """Response returned by POST /api/v1/search."""

    hits: list[SearchHit]
    total_hits: int = Field(ge=0)


class GuidelineDocument(BaseModel):
    """Structured cardiology guideline document for ingestion.

    ``content`` is the searchable child chunk. ``parent_id`` and
    ``parent_content`` support Parent Document Retrieval: the child chunk is
    embedded, while the parent text is returned as retrieval context.
    """

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    guideline: str = Field(min_length=1)
    section: str = Field(min_length=1)
    content: str = Field(min_length=1)
    recommended_diagnostic: str = Field(default="Clinical correlation")
    murmur_timing: str | None = None
    parent_id: str | None = None
    parent_content: str | None = None
    chunk_index: int = Field(default=0, ge=0)


class IngestRequest(BaseModel):
    """Batch ingestion request for adding guideline documents."""

    collection_name: str = Field(default="pcg_guidelines", min_length=1)
    documents: list[GuidelineDocument] = Field(min_length=1)


class IngestResponse(BaseModel):
    """Response returned by POST /api/v1/ingest."""

    collection_name: str
    ingested_count: int = Field(ge=0)
