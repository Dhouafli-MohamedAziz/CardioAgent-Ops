"""Offline retrieval evaluation for the seed cardiology guideline corpus."""

import json
from pathlib import Path

from qdrant_client import QdrantClient

from app.config import Settings
from app.ingest import SEED_GUIDELINES
from app.schemas import SearchRequest
from app.store import QdrantVectorStore, build_embedder


def _load_questions() -> list[dict[str, object]]:
    path = Path(__file__).resolve().parent / "eval_questions.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _build_store() -> tuple[QdrantVectorStore, QdrantClient]:
    settings = Settings(
        embedding_backend="hash",
        rerank_enabled=False,
        parent_retrieval=True,
    )
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(
        client=client,
        embedder=build_embedder(settings),
        default_collection=settings.collection_name,
        reranker=None,
        parent_retrieval=True,
    )
    store.upsert_documents(settings.collection_name, list(SEED_GUIDELINES))
    return store, client


def test_seed_corpus_recall_at_3_and_mrr() -> None:
    questions = _load_questions()
    store, client = _build_store()
    try:
        found = 0
        reciprocal_rank = 0.0
        for item in questions:
            query = str(item["query"])
            raw_expected = item.get("expected_ids", [])
            expected = (
                {str(doc_id) for doc_id in raw_expected}
                if isinstance(raw_expected, list)
                else set()
            )
            response = store.search(
                SearchRequest(
                    collection_name="pcg_guidelines",
                    query_text=query,
                    limit=3,
                )
            )
            ids = [hit.id for hit in response.hits]
            rank = next(
                (index for index, doc_id in enumerate(ids) if doc_id in expected),
                None,
            )
            if rank is not None:
                found += 1
                reciprocal_rank += 1.0 / (rank + 1)

        recall_at_3 = found / len(questions)
        mrr = reciprocal_rank / len(questions)

        assert recall_at_3 >= 0.8, f"Recall@3 too low: {recall_at_3:.3f}"
        assert mrr >= 0.6, f"MRR too low: {mrr:.3f}"
    finally:
        client.close()
