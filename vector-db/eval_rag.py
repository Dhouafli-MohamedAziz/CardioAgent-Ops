"""Retrieval evaluation for the CardioAgent-Ops Advanced RAG pipeline.

Runs a question/expected-document set through the same Qdrant store used by the
service and reports Recall@k and Mean Reciprocal Rank (MRR). By default it uses
the curated seed guidelines and the offline hash embedder so it can run without
network access; pass ``--backend sentence-transformers`` and/or ``--include-pdfs``
to evaluate the production path.

Usage (from vector-db/):
    python eval_rag.py
    python eval_rag.py --include-pdfs --rerank
    python eval_rag.py --backend sentence-transformers --model sentence-transformers/all-MiniLM-L6-v2
"""

import argparse
import json
from pathlib import Path

from qdrant_client import QdrantClient

from app.config import Settings
from app.ingest import SEED_GUIDELINES, load_corpus_documents
from app.schemas import SearchRequest
from app.store import QdrantVectorStore, build_embedder, build_reranker


def _load_questions(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation questions not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(
    settings: Settings,
    questions: list[dict[str, object]],
    limit: int,
    include_pdfs: bool,
) -> int:
    """Run the evaluation and print per-question results plus aggregate metrics."""
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(
        client=client,
        embedder=build_embedder(settings),
        default_collection=settings.collection_name,
        reranker=build_reranker(settings),
        rerank_candidates=settings.rerank_candidates,
        parent_retrieval=settings.parent_retrieval,
    )
    documents = (
        load_corpus_documents(
            docs_dir=settings.docs_dir,
            chunk_size=settings.chunk_size_chars,
            overlap=settings.chunk_overlap_chars,
        )
        if include_pdfs
        else list(SEED_GUIDELINES)
    )
    store.upsert_documents(settings.collection_name, documents)

    found = 0
    reciprocal_rank = 0.0
    top1_scores: list[float] = []

    print(f"Corpus: {len(documents)} chunks | limit={limit}")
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
                collection_name=settings.collection_name,
                query_text=query,
                limit=limit,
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
        if response.hits:
            top1_scores.append(response.hits[0].score)
        status = f"hit@{rank + 1}" if rank is not None else "MISS"
        print(f"[{status}] {query[:70]} -> {ids}")

    recall = found / len(questions) if questions else 0.0
    mrr = reciprocal_rank / len(questions) if questions else 0.0
    mean_top1 = sum(top1_scores) / len(top1_scores) if top1_scores else 0.0
    print()
    print(f"Recall@{limit}: {recall:.3f} ({found}/{len(questions)})")
    print(f"MRR: {mrr:.3f}")
    print(f"Mean top-1 score: {mean_top1:.3f}")
    client.close()
    return 0 if recall > 0.0 else 1


def main() -> None:
    """CLI entry point for RAG retrieval evaluation."""
    parser = argparse.ArgumentParser(description="CardioAgent-Ops RAG evaluation")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("tests/eval_questions.json"),
        help="Path to the JSON question set",
    )
    parser.add_argument("--backend", default=None, help="Embedding backend override")
    parser.add_argument("--model", default=None, help="Embedding model override")
    parser.add_argument("--rerank", action="store_true", help="Enable cross-encoder reranking")
    parser.add_argument("--include-pdfs", action="store_true", help="Also index PDFs under DOCS_DIR")
    parser.add_argument("--limit", type=int, default=3, help="Top-k to evaluate")
    args = parser.parse_args()

    overrides: dict[str, object] = {}
    if args.backend:
        overrides["embedding_backend"] = args.backend
    if args.model:
        overrides["embedding_model"] = args.model
    if args.rerank:
        overrides["rerank_enabled"] = True
    settings = Settings(**overrides)

    questions = _load_questions(args.questions)
    raise SystemExit(
        evaluate(
            settings=settings,
            questions=questions,
            limit=args.limit,
            include_pdfs=args.include_pdfs,
        )
    )


if __name__ == "__main__":
    main()
