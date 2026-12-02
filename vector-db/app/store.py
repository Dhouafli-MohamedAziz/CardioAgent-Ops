"""Qdrant vector store and pluggable text embedder for vector-db."""

import hashlib
import logging
import math
import re
import uuid
from typing import Any, Protocol

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import Settings
from app.errors import VectorDBError
from app.schemas import GuidelineDocument, SearchHit, SearchRequest, SearchResponse

logger = logging.getLogger("vector_db.store")

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class TextEmbedder(Protocol):
    """Protocol for dense vector embedding backends."""

    @property
    def dim(self) -> int: ...

    def embed(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    """Protocol for cross-encoder reranking backends."""

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class FeatureHashEmbedder:
    """Deterministic, offline n-gram feature-hashing embedder (L2-normalized)."""

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec.tolist()

        # Unigrams + bigrams for strong clinical phrase matching offline
        grams = list(tokens) + [
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        ]
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()


class SentenceTransformerEmbedder:
    """Optional Sentence-Transformers dense embedder when installed."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        if hasattr(self._model, "get_embedding_dimension"):
            self._dim = int(self._model.get_embedding_dimension())
        else:
            self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        vec = self._model.encode(text, normalize_embeddings=True)
        return [float(x) for x in vec]


class FastEmbedEmbedder:
    """Lite dense embedder backed by FastEmbed (ONNX, no PyTorch)."""

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        dimension = getattr(self._model, "embedding_size", None)
        if not isinstance(dimension, int):
            dimension = TextEmbedding.get_embedding_size(model_name)
        self._dim = int(dimension)

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        vector = next(iter(self._model.embed([text])))
        return [float(value) for value in vector]


class FastEmbedReranker:
    """Cross-encoder reranker backed by FastEmbed (ONNX, no PyTorch)."""

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return cross-encoder relevance scores for each passage."""
        if not passages:
            return []
        return [float(value) for value in self._model.rerank(query, passages)]


class CrossEncoderReranker:
    """Optional cross-encoder reranker backed by Sentence-Transformers."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return raw cross-encoder relevance scores for each passage."""
        if not passages:
            return []
        pairs = [(query, passage) for passage in passages]
        raw = self._model.predict(pairs)
        return [float(value) for value in np.asarray(raw).reshape(-1)]


def build_embedder(settings: Settings) -> TextEmbedder:
    """Instantiate configured embedding backend, falling back to offline hash embedder."""
    backend = settings.embedding_backend.lower()
    if backend == "fastembed":
        try:
            return FastEmbedEmbedder(
                settings.embedding_model,
                cache_dir=settings.embedding_cache_dir,
            )
        except (ImportError, OSError) as exc:
            logger.warning("fastembed_unavailable_falling_back_to_hash error=%s", exc)
    elif backend == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(settings.embedding_model)
        except (ImportError, OSError) as exc:
            logger.warning(
                "sentence_transformers_unavailable_falling_back_to_hash error=%s", exc
            )
    return FeatureHashEmbedder(dim=settings.embedding_dim)


def build_reranker(settings: Settings) -> Reranker | None:
    """Instantiate the cross-encoder reranker when enabled and available."""
    if not settings.rerank_enabled:
        return None
    backend = settings.rerank_backend.lower()
    try:
        if backend == "fastembed":
            return FastEmbedReranker(
                settings.rerank_model,
                cache_dir=settings.embedding_cache_dir,
            )
        if backend == "sentence-transformers":
            return CrossEncoderReranker(settings.rerank_model)
    except (ImportError, OSError) as exc:
        logger.warning("reranker_unavailable_reranking_disabled error=%s", exc)
    return None


def _doc_point_id(doc_id: str) -> str:
    """Map an arbitrary string document ID to a deterministic UUID for Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id))


def _build_qdrant_filter(raw_filter: dict[str, Any] | None) -> Filter | None:
    if not raw_filter:
        return None
    conditions = [
        FieldCondition(key=str(key), match=MatchValue(value=val))
        for key, val in raw_filter.items()
    ]
    return Filter(must=conditions)


class QdrantVectorStore:
    """Qdrant-backed vector store with parent retrieval and reranking."""

    def __init__(
        self,
        client: QdrantClient,
        embedder: TextEmbedder,
        default_collection: str = "pcg_guidelines",
        reranker: Reranker | None = None,
        rerank_candidates: int = 20,
        parent_retrieval: bool = True,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._reranker = reranker
        self._rerank_candidates = rerank_candidates
        self._parent_retrieval = parent_retrieval
        self.default_collection = default_collection

    def ensure_collection(self, collection_name: str) -> None:
        """Create collection with cosine distance if it does not yet exist."""
        if not self._client.collection_exists(collection_name):
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=self._embedder.dim,
                    distance=Distance.COSINE,
                ),
            )

    def count_documents(self, collection_name: str | None = None) -> int:
        """Return number of indexed points in collection."""
        target = collection_name or self.default_collection
        if not self._client.collection_exists(target):
            return 0
        return int(self._client.count(collection_name=target).count)

    def upsert_documents(
        self, collection_name: str, documents: list[GuidelineDocument]
    ) -> int:
        """Embed and upsert guideline child chunks with parent context."""
        self.ensure_collection(collection_name)
        points: list[PointStruct] = []
        for doc in documents:
            searchable = f"{doc.title}. {doc.guideline}. {doc.content}"
            vector = self._embedder.embed(searchable)
            parent_id = doc.parent_id or doc.id
            parent_content = doc.parent_content or doc.content
            payload = {
                "doc_id": doc.id,
                "parent_id": parent_id,
                "chunk_index": doc.chunk_index,
                "title": doc.title,
                "guideline": doc.guideline,
                "section": doc.section,
                "content": doc.content,
                "parent_content": parent_content,
                "recommended_diagnostic": doc.recommended_diagnostic,
                "murmur_timing": doc.murmur_timing,
            }
            points.append(
                PointStruct(
                    id=_doc_point_id(doc.id),
                    vector=vector,
                    payload=payload,
                )
            )

        self._client.upsert(collection_name=collection_name, points=points)
        return len(points)

    @staticmethod
    def _collapse_to_parents(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep the best-scoring child per parent document."""
        best: dict[str, dict[str, Any]] = {}
        for candidate in candidates:
            payload = candidate["payload"]
            parent_id = str(payload.get("parent_id") or candidate["id"])
            current = best.get(parent_id)
            if current is None or candidate["vector_score"] > current["vector_score"]:
                best[parent_id] = candidate
        return list(best.values())

    def _passage_for(self, candidate: dict[str, Any]) -> str:
        """Return the text used for cross-encoder scoring."""
        payload = candidate["payload"]
        if self._parent_retrieval:
            return str(payload.get("parent_content") or payload.get("content", ""))
        return str(payload.get("content", ""))

    @staticmethod
    def _sigmoid(value: float) -> float:
        clipped = max(-50.0, min(50.0, value))
        return 1.0 / (1.0 + math.exp(-clipped))

    def search(self, request: SearchRequest) -> SearchResponse:
        """Run vector search, collapse child hits to parents, then rerank to top-k."""
        if not self._client.collection_exists(request.collection_name):
            raise VectorDBError(
                404,
                "COLLECTION_NOT_FOUND",
                f"Collection '{request.collection_name}' does not exist.",
            )

        query_vec = self._embedder.embed(request.query_text)
        q_filter = _build_qdrant_filter(request.filter)
        candidate_limit = (
            max(request.limit, self._rerank_candidates)
            if self._reranker is not None
            else request.limit
        )

        response = self._client.query_points(
            collection_name=request.collection_name,
            query=query_vec,
            query_filter=q_filter,
            limit=candidate_limit,
            score_threshold=request.score_threshold,
            with_payload=True,
        )

        candidates: list[dict[str, Any]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            doc_id = str(payload.pop("doc_id", point.id))
            vector_score = max(0.0, min(1.0, float(point.score)))
            candidates.append(
                {
                    "id": doc_id,
                    "vector_score": vector_score,
                    "payload": payload,
                }
            )

        if self._parent_retrieval and candidates:
            candidates = self._collapse_to_parents(candidates)

        if self._reranker is not None and candidates:
            passages = [self._passage_for(candidate) for candidate in candidates]
            raw_scores = self._reranker.score(request.query_text, passages)
            for candidate, raw_score in zip(candidates, raw_scores, strict=True):
                candidate["rerank_score"] = self._sigmoid(raw_score)
            candidates.sort(
                key=lambda item: (item["rerank_score"], item["vector_score"]),
                reverse=True,
            )
        else:
            candidates.sort(key=lambda item: item["vector_score"], reverse=True)

        hits: list[SearchHit] = []
        for candidate in candidates[: request.limit]:
            payload = dict(candidate["payload"])
            child_content = str(payload.get("content", ""))
            parent_id = str(payload.get("parent_id") or candidate["id"])
            payload["vector_score"] = round(candidate["vector_score"], 6)

            if self._parent_retrieval:
                payload["content"] = str(payload.get("parent_content") or child_content)
                payload["chunk_content"] = child_content
                payload["chunk_id"] = candidate["id"]

            if "rerank_score" in candidate:
                payload["rerank_score"] = round(candidate["rerank_score"], 6)

            score = float(candidate.get("rerank_score", candidate["vector_score"]))
            hit_id = parent_id if self._parent_retrieval else candidate["id"]
            hits.append(SearchHit(id=hit_id, score=score, payload=payload))

        return SearchResponse(hits=hits, total_hits=len(hits))
