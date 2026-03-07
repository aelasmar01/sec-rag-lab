from __future__ import annotations

from pathlib import Path

import pytest
from apps.api.deps import get_db_session
from apps.api.main import app
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from src.db.models import (
    AnswerEvaluation,
    Chunk,
    ChunkEmbedding,
    Document,
    EmbeddingMetadata,
    QueryRun,
    RetrievalResult,
)
from src.ingestion.pipelines import ChunkingService, IngestionService
from src.rag.advanced import build_advanced_rag_pipeline
from src.retrieval.vector import HashEmbedder, VectorEmbeddingService


def _seed_ingested_embeddings(db_session: Session) -> None:
    db_session.query(AnswerEvaluation).delete()
    db_session.query(RetrievalResult).delete()
    db_session.query(QueryRun).delete()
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

    embedder = HashEmbedder(dimensions=3072)
    VectorEmbeddingService(session=db_session, embedder=embedder).embed_chunks(
        limit=500,
        batch_size=32,
        force=True,
    )
    db_session.commit()


@pytest.mark.integration
def test_advanced_rag_pipeline_returns_cited_answer_and_persists_run(db_session: Session) -> None:
    _seed_ingested_embeddings(db_session)

    pipeline = build_advanced_rag_pipeline(
        session=db_session,
        embedder=HashEmbedder(dimensions=3072),
        answer_generator_provider="template",
        answer_model_name="extractive-template-v1",
    )
    report = pipeline.run(
        query="What does NIST recommend for privileged access review frequency?",
        mode="hybrid",
        top_k=4,
        rerank=True,
        rerank_top_n=4,
        persist_run=True,
    )

    assert report.answer
    assert report.query_run_id is not None
    assert report.citations
    assert "[C1]" in report.answer
    assert any("nist_access_review" in item.source.lower() for item in report.citations)
    assert report.retrieval_results

    query_run = db_session.query(QueryRun).filter(QueryRun.id == report.query_run_id).one()
    assert query_run.status == "completed"
    assert query_run.latency_ms is not None
    assert query_run.metadata_json.get("citation_count") == len(report.citations)

    retrieval_rows = (
        db_session.query(RetrievalResult)
        .filter(RetrievalResult.query_run_id == report.query_run_id)
        .count()
    )
    assert retrieval_rows == len(report.retrieval_results)

    evaluation_rows = (
        db_session.query(AnswerEvaluation)
        .filter(AnswerEvaluation.query_run_id == report.query_run_id)
        .all()
    )
    metric_names = {row.metric_name for row in evaluation_rows}
    assert "citation_count" in metric_names
    assert "retrieved_chunk_count" in metric_names


@pytest.mark.integration
def test_query_endpoint_returns_cited_answer_payload(db_session: Session) -> None:
    _seed_ingested_embeddings(db_session)

    def _override_db_session() -> Session:
        return db_session

    app.dependency_overrides[get_db_session] = _override_db_session
    client = TestClient(app)
    try:
        response = client.post(
            "/query",
            json={
                "query": "What does NIST recommend for privileged access review frequency?",
                "mode": "hybrid",
                "top_k": 4,
                "rerank": True,
                "rerank_top_n": 4,
                "embedding_provider": "hash",
                "embedding_dimensions": 3072,
                "answer_generator_provider": "template",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["answer"]
    assert payload["query_run_id"]
    assert payload["citations"]
    assert payload["retrieval_results"]
    assert any("nist_access_review" in item["source"].lower() for item in payload["citations"])
