from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.orm import Session
from src.db.models import Chunk, ChunkEmbedding, Document, EmbeddingMetadata
from src.ingestion.pipelines import ChunkingService, IngestionService
from src.retrieval.hybrid import RetrievalBenchmarkRunner, RetrievalModeRunner
from src.retrieval.keyword import KeywordRetriever
from src.retrieval.vector import HashEmbedder, VectorEmbeddingService, VectorRetriever


def _seed_ingested_chunks(db_session: Session) -> None:
    db_session.query(EmbeddingMetadata).delete()
    db_session.query(ChunkEmbedding).delete()
    db_session.query(Chunk).delete()
    db_session.query(Document).delete()
    db_session.commit()

    ingest_service = IngestionService(session=db_session, min_text_length=10)
    ingest_service.ingest_path(input_path=Path("data/raw"), dry_run=False)

    chunk_service = ChunkingService(session=db_session, chunk_size=220, chunk_overlap=40)
    chunk_report = chunk_service.chunk_documents(strategy="section-aware", limit=100)
    assert chunk_report.chunks_created > 0
    db_session.commit()


@pytest.mark.integration
def test_keyword_retrieval_works_independently(db_session: Session) -> None:
    _seed_ingested_chunks(db_session)

    keyword = KeywordRetriever(session=db_session)
    report = keyword.retrieve(
        query="audit logging guidance",
        top_k=3,
    )

    assert report.mode == "keyword"
    assert report.results
    assert any("nist_access_review" in hit.source for hit in report.results)


@pytest.mark.integration
def test_hybrid_retrieval_combines_vector_and_keyword_signals(db_session: Session) -> None:
    _seed_ingested_chunks(db_session)

    embedder = HashEmbedder(dimensions=3072)
    VectorEmbeddingService(session=db_session, embedder=embedder).embed_chunks(
        limit=500,
        batch_size=32,
        force=True,
    )
    db_session.commit()

    mode_runner = RetrievalModeRunner(
        vector_retriever=VectorRetriever(session=db_session, embedder=embedder),
        keyword_retriever=KeywordRetriever(session=db_session),
    )
    report = mode_runner.retrieve(
        mode="hybrid",
        query="privileged access review frequency",
        top_k=3,
    )

    assert report.mode == "hybrid"
    assert len(report.results) == 3
    assert all(hit.retriever == "hybrid" for hit in report.results)
    for hit in report.results:
        fusion = hit.metadata.get("fusion")
        assert isinstance(fusion, dict)
        assert fusion.get("method") == "rrf"


@pytest.mark.integration
def test_benchmark_reports_hybrid_vs_vector_recall(db_session: Session) -> None:
    _seed_ingested_chunks(db_session)

    embedder = HashEmbedder(dimensions=3072)
    VectorEmbeddingService(session=db_session, embedder=embedder).embed_chunks(
        limit=500,
        batch_size=32,
        force=True,
    )
    db_session.commit()

    runner = RetrievalBenchmarkRunner(
        vector_retriever=VectorRetriever(session=db_session, embedder=embedder),
        keyword_retriever=KeywordRetriever(session=db_session),
    )
    cases = runner.load_cases(Path("data/benchmark/retrieval_compare_cases.json"))
    report = runner.run(cases=cases, top_k=1)

    assert report.total_cases > 0
    assert report.hybrid_recall_at_k >= report.vector_recall_at_k
    assert report.hybrid_hits >= report.vector_hits
    assert report.hybrid_improved_cases
