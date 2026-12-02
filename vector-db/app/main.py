"""CardioAgent-Ops Vector DB FastAPI application (Qdrant + RAG)."""

import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from qdrant_client import QdrantClient

from app.config import Settings, get_settings
from app.errors import register_exception_handlers
from app.ingest import load_corpus_documents
from app.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
)
from app.store import QdrantVectorStore, build_embedder, build_reranker

logger = logging.getLogger("vector_db")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def get_store(request: Request) -> QdrantVectorStore:
    """Return the application-scoped QdrantVectorStore instance."""
    return request.app.state.store


def create_app(
    settings: Settings | None = None,
    qdrant_client: QdrantClient | None = None,
    auto_seed: bool = True,
) -> FastAPI:
    """Create and configure the Vector DB FastAPI application."""
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        owns_client = qdrant_client is None
        if owns_client:
            cfg.qdrant_path.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(cfg.qdrant_path))
        else:
            client = qdrant_client

        embedder = build_embedder(cfg)
        reranker = build_reranker(cfg)
        store = QdrantVectorStore(
            client=client,
            embedder=embedder,
            default_collection=cfg.collection_name,
            reranker=reranker,
            rerank_candidates=cfg.rerank_candidates,
            parent_retrieval=cfg.parent_retrieval,
        )
        logger.info(
            "vector_store_ready embedder=%s reranker=%s parent_retrieval=%s",
            type(embedder).__name__,
            type(reranker).__name__ if reranker is not None else "none",
            cfg.parent_retrieval,
        )
        if auto_seed and store.count_documents(cfg.collection_name) == 0:
            docs = load_corpus_documents(
                docs_dir=cfg.docs_dir,
                chunk_size=cfg.chunk_size_chars,
                overlap=cfg.chunk_overlap_chars,
            )
            count = store.upsert_documents(cfg.collection_name, docs)
            logger.info("seeded_guidelines collection=%s count=%d", cfg.collection_name, count)

        application.state.settings = cfg
        application.state.store = store
        try:
            yield
        finally:
            if owns_client:
                client.close()

    application = FastAPI(
        title="CardioAgent-Ops Vector DB",
        version=cfg.service_version,
        lifespan=lifespan,
    )
    register_exception_handlers(application)

    @application.get("/health", response_model=HealthResponse)
    async def health(
        store: Annotated[QdrantVectorStore, Depends(get_store)],
    ) -> HealthResponse:
        """Liveness probe reporting indexed guideline count."""
        return HealthResponse(
            status="ok",
            service=cfg.service_name,
            version=cfg.service_version,
            indexed_documents=store.count_documents(cfg.collection_name),
        )

    @application.post("/api/v1/search", response_model=SearchResponse)
    async def search(
        payload: SearchRequest,
        store: Annotated[QdrantVectorStore, Depends(get_store)],
    ) -> SearchResponse:
        """Search cardiology guidelines using dense similarity and metadata filters."""
        result = store.search(payload)
        logger.info(
            "vector_search collection=%s total_hits=%d limit=%d",
            payload.collection_name,
            result.total_hits,
            payload.limit,
        )
        return result

    @application.post("/api/v1/ingest", response_model=IngestResponse)
    async def ingest(
        payload: IngestRequest,
        store: Annotated[QdrantVectorStore, Depends(get_store)],
    ) -> IngestResponse:
        """Upsert guideline documents into the specified Qdrant collection."""
        count = store.upsert_documents(payload.collection_name, payload.documents)
        return IngestResponse(
            collection_name=payload.collection_name,
            ingested_count=count,
        )

    return application


app = create_app()
