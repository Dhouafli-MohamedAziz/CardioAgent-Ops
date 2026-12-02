"""Offline tests for parent retrieval and cross-encoder reranking plumbing."""

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.config import Settings
from app.ingest import extract_pdf_documents
from app.schemas import GuidelineDocument, SearchRequest
from app.store import (
    FeatureHashEmbedder,
    QdrantVectorStore,
    build_embedder,
    build_reranker,
)


class ConstantEmbedder:
    """Embedder returning the same unit vector for every text."""

    @property
    def dim(self) -> int:
        return 4

    def embed(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class KeywordReranker:
    """Deterministic reranker that boosts a fixed target keyword."""

    def __init__(self, keyword: str) -> None:
        self._keyword = keyword.lower()

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [
            10.0 if self._keyword in passage.lower() else 0.0
            for passage in passages
        ]


def _doc(
    doc_id: str,
    content: str,
    parent_id: str,
    parent_content: str,
    chunk_index: int = 0,
) -> GuidelineDocument:
    return GuidelineDocument(
        id=doc_id,
        title=f"Title {parent_id}",
        guideline="ESC Guidelines",
        section="1.0",
        content=content,
        recommended_diagnostic="TTE",
        murmur_timing="systolic",
        parent_id=parent_id,
        parent_content=parent_content,
        chunk_index=chunk_index,
    )


def test_parent_retrieval_deduplicates_children() -> None:
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(
        client=client,
        embedder=FeatureHashEmbedder(dim=64),
        reranker=None,
        parent_retrieval=True,
    )
    store.upsert_documents(
        "pcg_guidelines",
        [
            _doc(
                "p1-c0",
                "systolic murmur aortic stenosis",
                parent_id="p1",
                parent_content="Full parent one: systolic murmur aortic stenosis context.",
            ),
            _doc(
                "p1-c1",
                "ejection click radiating carotids",
                parent_id="p1",
                parent_content="Full parent one: systolic murmur aortic stenosis context.",
                chunk_index=1,
            ),
            _doc(
                "p2-c0",
                "diastolic rumble mitral stenosis",
                parent_id="p2",
                parent_content="Full parent two: diastolic rumble mitral stenosis context.",
            ),
        ],
    )
    response = store.search(
        SearchRequest(
            collection_name="pcg_guidelines",
            query_text="systolic murmur aortic stenosis carotids",
            limit=3,
        )
    )
    ids = [hit.id for hit in response.hits]
    assert ids.count("p1") == 1
    parent_hit = next(hit for hit in response.hits if hit.id == "p1")
    assert parent_hit.payload["content"].startswith("Full parent one")
    assert parent_hit.payload["chunk_content"] in {
        "systolic murmur aortic stenosis",
        "ejection click radiating carotids",
    }
    assert "chunk_id" in parent_hit.payload
    client.close()


def test_cross_encoder_reranker_reorders_and_normalizes_scores() -> None:
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(
        client=client,
        embedder=ConstantEmbedder(),
        reranker=KeywordReranker("mitral"),
        rerank_candidates=10,
        parent_retrieval=True,
    )
    store.upsert_documents(
        "pcg_guidelines",
        [
            _doc(
                "doc-aortic",
                "systolic ejection murmur aortic stenosis",
                parent_id="doc-aortic",
                parent_content="systolic ejection murmur aortic stenosis",
            ),
            _doc(
                "doc-mitral",
                "holosystolic murmur apex axilla mitral regurgitation",
                parent_id="doc-mitral",
                parent_content="holosystolic murmur apex axilla mitral regurgitation",
            ),
        ],
    )
    response = store.search(
        SearchRequest(
            collection_name="pcg_guidelines",
            query_text="mitral regurgitation axilla",
            limit=2,
        )
    )
    assert response.hits[0].id == "doc-mitral"
    assert 0.0 <= response.hits[0].score <= 1.0
    assert response.hits[0].payload["rerank_score"] > 0.99
    client.close()


def test_extract_pdf_documents_groups_chunks_by_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "esc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 synthetic")

    class FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakeReader:
        def __init__(self, _path: str) -> None:
            self.pages = [
                FakePage("systolic murmur aortic stenosis " * 40),
                FakePage("diastolic rumble mitral stenosis " * 40),
            ]

    monkeypatch.setattr("app.ingest.PdfReader", FakeReader)
    documents = extract_pdf_documents(pdf_path, chunk_size=100, overlap=20)

    parent_ids = {document.parent_id for document in documents}
    assert len(parent_ids) == 2
    assert all(document.parent_content for document in documents)
    assert all(document.chunk_index >= 0 for document in documents)
    assert {document.murmur_timing for document in documents} == {
        "systolic",
        "diastolic",
    }


def test_builders_respect_offline_defaults() -> None:
    assert isinstance(build_embedder(Settings(embedding_backend="hash")), FeatureHashEmbedder)
    assert build_reranker(Settings(rerank_enabled=False)) is None
