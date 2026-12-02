"""Offline unit and API tests for the CardioAgent-Ops vector-db microservice."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from qdrant_client import QdrantClient

from app.config import Settings
from app.ingest import SEED_GUIDELINES, chunk_text
from app.main import create_app


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@asynccontextmanager
async def _async_client(
    settings: Settings,
    auto_seed: bool = True,
) -> AsyncIterator[httpx.AsyncClient]:
    mem_qdrant = QdrantClient(":memory:")
    app = create_app(settings=settings, qdrant_client=mem_qdrant, auto_seed=auto_seed)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        yield client
    mem_qdrant.close()


def test_chunk_text_overlap_and_empty() -> None:
    assert chunk_text("   ") == []
    assert chunk_text("short clinical note", chunk_size=100, overlap=20) == [
        "short clinical note"
    ]
    long_text = " ".join(f"word{i}" for i in range(60))
    chunks = chunk_text(long_text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


@pytest.mark.anyio
async def test_health_and_auto_seed(tmp_path: Path) -> None:
    settings = Settings(docs_dir=tmp_path)
    async with _async_client(settings, auto_seed=True) as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "vector-db"
    assert body["indexed_documents"] == len(SEED_GUIDELINES)


@pytest.mark.anyio
async def test_search_contract_and_metadata_filter(tmp_path: Path) -> None:
    settings = Settings(docs_dir=tmp_path)
    async with _async_client(settings, auto_seed=True) as client:
        resp = await client.post(
            "/api/v1/search",
            json={
                "collection_name": "pcg_guidelines",
                "query_text": "pathological systolic murmur aortic valve ejection click",
                "limit": 2,
                "score_threshold": 0.0,
                "filter": {"murmur_timing": "systolic"},
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_hits"] == len(data["hits"])
    assert 1 <= data["total_hits"] <= 2
    assert data["hits"][0]["id"] == "guideline-valve-004"
    assert data["hits"][0]["payload"]["murmur_timing"] == "systolic"
    assert "recommended_diagnostic" in data["hits"][0]["payload"]


@pytest.mark.anyio
async def test_ingest_and_missing_collection_error(tmp_path: Path) -> None:
    settings = Settings(docs_dir=tmp_path)
    async with _async_client(settings, auto_seed=False) as client:
        missing = await client.post(
            "/api/v1/search",
            json={
                "collection_name": "nonexistent",
                "query_text": "aortic stenosis",
            },
        )
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "COLLECTION_NOT_FOUND"

        ingest_resp = await client.post(
            "/api/v1/ingest",
            json={
                "collection_name": "pcg_guidelines",
                "documents": [
                    {
                        "id": "custom-doc-01",
                        "title": "Tricuspid Regurgitation",
                        "guideline": "ESC Guidelines",
                        "section": "8.1",
                        "content": "Holosystolic murmur increasing with inspiration (Carvallo sign).",
                        "recommended_diagnostic": "TTE",
                        "murmur_timing": "systolic",
                    }
                ],
            },
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["ingested_count"] == 1

        search_resp = await client.post(
            "/api/v1/search",
            json={
                "collection_name": "pcg_guidelines",
                "query_text": "Carvallo sign tricuspid regurgitation",
                "limit": 1,
            },
        )
        assert search_resp.status_code == 200
        assert search_resp.json()["hits"][0]["id"] == "custom-doc-01"
