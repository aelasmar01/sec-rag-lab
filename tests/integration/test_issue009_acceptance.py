from __future__ import annotations

from pathlib import Path

import pytest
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
from src.eval import (
    AdvancedRagBenchmarkRunner,
    write_benchmark_json,
    write_benchmark_markdown,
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
def test_eval_harness_runs_dataset_and_writes_reports(db_session: Session, tmp_path: Path) -> None:
    _seed_ingested_embeddings(db_session)
    dataset = Path("data/benchmark/advanced_rag_eval_cases.json")
    assert dataset.exists()

    pipeline = build_advanced_rag_pipeline(
        session=db_session,
        embedder=HashEmbedder(dimensions=3072),
        answer_generator_provider="template",
        answer_model_name="extractive-template-v1",
    )
    runner = AdvancedRagBenchmarkRunner(pipeline=pipeline)
    cases = runner.load_cases(dataset_path=dataset)
    report = runner.run(
        cases=cases,
        dataset_path=dataset,
        mode="hybrid",
        top_k=4,
        rerank=True,
        rerank_top_n=4,
        persist_runs=False,
    )

    assert report.total_cases == len(cases)
    assert report.total_cases > 0
    assert 0.0 <= report.retrieval_hit_rate <= 1.0
    assert 0.0 <= report.citation_hit_rate <= 1.0
    assert report.avg_latency_ms >= 0.0
    assert report.categories
    assert any(item.category == "policy_guidance" for item in report.categories)

    json_report = write_benchmark_json(report=report, output_path=tmp_path / "eval_report.json")
    markdown_report = write_benchmark_markdown(
        report=report,
        output_path=tmp_path / "eval_report.md",
    )

    assert json_report.exists()
    assert markdown_report.exists()
    markdown_text = markdown_report.read_text(encoding="utf-8")
    assert "Overall Metrics" in markdown_text
