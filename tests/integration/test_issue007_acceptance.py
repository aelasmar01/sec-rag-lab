from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.orm import Session
from src.core.models import RetrievalReport
from src.db.models import (
    Chunk,
    ChunkEmbedding,
    Document,
    EmbeddingMetadata,
    QueryRun,
    RetrievalResult,
)
from src.db.repos import QueryRunRepository
from src.ingestion.pipelines import ChunkingService, IngestionService
from src.retrieval.hybrid import RetrievalModeRunner
from src.retrieval.keyword import KeywordRetriever
from src.retrieval.rerank import RerankService, build_reranker
from src.retrieval.vector import HashEmbedder, VectorEmbeddingService, VectorRetriever


def _seed_ingested_chunks(db_session: Session) -> int:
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
    db_session.commit()
    return chunk_report.chunks_created


def _with_rank_trace(report: RetrievalReport) -> RetrievalReport:
    traced_hits = [
        hit.model_copy(
            update={
                "pre_rerank_rank": hit.rank,
                "post_rerank_rank": hit.rank,
            }
        )
        for hit in report.results
    ]
    return report.model_copy(update={"results": traced_hits})


@pytest.mark.integration
def test_reranking_can_be_toggled_and_changes_rank_order(db_session: Session) -> None:
    chunk_count = _seed_ingested_chunks(db_session)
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
    base_report = _with_rank_trace(
        mode_runner.retrieve(
            mode="vector",
            query="cwe 79 injection script browser output encoding",
            top_k=chunk_count,
        )
    )

    assert base_report.results
    assert all(hit.pre_rerank_rank == hit.rank for hit in base_report.results)
    assert all(hit.post_rerank_rank == hit.rank for hit in base_report.results)

    reranked = RerankService(reranker=build_reranker("token-overlap")).apply(
        query=base_report.query,
        report=base_report,
        top_n=chunk_count,
    )

    assert reranked.rerank is not None
    assert reranked.rerank.applied is True
    assert reranked.rerank.moved_count > 0
    assert any(hit.pre_rerank_rank != hit.post_rerank_rank for hit in reranked.results)
    assert all("rerank" in hit.metadata for hit in reranked.results)


@pytest.mark.integration
def test_query_run_persists_pre_and_post_rerank_rank_movement(db_session: Session) -> None:
    chunk_count = _seed_ingested_chunks(db_session)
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
    base_report = _with_rank_trace(
        mode_runner.retrieve(
            mode="vector",
            query="account owner remediation stale privileges",
            top_k=chunk_count,
        )
    )
    reranked = RerankService(reranker=build_reranker("token-overlap")).apply(
        query=base_report.query,
        report=base_report,
        top_n=chunk_count,
    )

    repo = QueryRunRepository(session=db_session)
    query_run = repo.create_query_run(
        query_text=reranked.query,
        normalized_query=reranked.query.lower().strip(),
        selected_strategy=reranked.mode,
        routing_rationale="integration-test-rerank",
        status="completed",
        metadata={"rerank_enabled": True, "top_k": reranked.top_k},
    )
    repo.replace_retrieval_results(query_run_id=query_run.id, hits=reranked.results)
    db_session.commit()

    rows = repo.list_retrieval_results(query_run.id)

    assert rows
    assert len(rows) == len(reranked.results)
    assert all(row.pre_rerank_rank is not None for row in rows)
    assert all(row.post_rerank_rank is not None for row in rows)
    assert any(row.pre_rerank_rank != row.post_rerank_rank for row in rows)
