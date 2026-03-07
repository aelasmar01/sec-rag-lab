from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import func, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from src.db.models import Chunk, ChunkEmbedding, Document, EmbeddingMetadata
from src.ingestion.pipelines import ChunkingService, IngestionService
from src.retrieval.vector import HashEmbedder, VectorEmbeddingService, VectorRetriever


def _reset_seed_tables(db_session: Session) -> None:
    db_session.query(EmbeddingMetadata).delete()
    db_session.query(ChunkEmbedding).delete()
    db_session.query(Chunk).delete()
    db_session.query(Document).delete()
    db_session.commit()


def _seed_chunked_corpus(db_session: Session) -> int:
    ingest_service = IngestionService(session=db_session, min_text_length=10)
    ingest_service.ingest_path(input_path=Path("data/raw"), dry_run=False)

    chunk_service = ChunkingService(session=db_session, chunk_size=220, chunk_overlap=40)
    chunk_report = chunk_service.chunk_documents(strategy="section-aware", limit=100)
    db_session.commit()

    assert chunk_report.chunks_created > 0
    return chunk_report.chunks_created


@pytest.mark.integration
def test_migration_head_revision_is_0002_chunk_embeddings(db_engine: Engine) -> None:
    with db_engine.connect() as conn:
        revision = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()

    assert revision == "0002_chunk_embeddings"


@pytest.mark.integration
def test_embed_chunks_writes_consistent_rows_and_upserts(db_session: Session) -> None:
    _reset_seed_tables(db_session)
    chunk_count = _seed_chunked_corpus(db_session)

    embedder = HashEmbedder(dimensions=3072)
    embed_service = VectorEmbeddingService(session=db_session, embedder=embedder)

    first_report = embed_service.embed_chunks(limit=500, batch_size=32, force=True)
    db_session.commit()

    assert first_report.embedded_chunks == chunk_count

    embedding_count = db_session.query(ChunkEmbedding).count()
    metadata_count = db_session.query(EmbeddingMetadata).count()
    distinct_embedding_chunks = (
        db_session.query(func.count(func.distinct(ChunkEmbedding.chunk_id))).scalar()
    )
    distinct_metadata_chunks = (
        db_session.query(func.count(func.distinct(EmbeddingMetadata.chunk_id))).scalar()
    )

    assert embedding_count == chunk_count
    assert metadata_count == chunk_count
    assert distinct_embedding_chunks == chunk_count
    assert distinct_metadata_chunks == chunk_count

    first_vector_refs = {
        str(row.chunk_id): row.vector_store_ref for row in db_session.query(EmbeddingMetadata).all()
    }

    second_report = embed_service.embed_chunks(limit=500, batch_size=32, force=True)
    db_session.commit()

    assert second_report.embedded_chunks == chunk_count
    assert db_session.query(ChunkEmbedding).count() == chunk_count
    assert db_session.query(EmbeddingMetadata).count() == chunk_count

    second_vector_refs = {
        str(row.chunk_id): row.vector_store_ref for row in db_session.query(EmbeddingMetadata).all()
    }
    assert first_vector_refs == second_vector_refs


@pytest.mark.integration
def test_vector_retrieve_returns_top_k_scored_hits_and_nist_relevance(db_session: Session) -> None:
    _reset_seed_tables(db_session)
    _seed_chunked_corpus(db_session)

    embedder = HashEmbedder(dimensions=3072)
    embed_service = VectorEmbeddingService(session=db_session, embedder=embedder)
    embed_service.embed_chunks(limit=500, batch_size=32, force=True)

    retriever = VectorRetriever(session=db_session, embedder=embedder)
    report = retriever.retrieve(
        query="What does NIST recommend for privileged access review frequency?",
        top_k=3,
    )

    assert len(report.results) == 3

    for hit in report.results:
        assert 0.0 <= hit.score <= 1.0
        assert hit.source
        assert hit.title
        assert isinstance(hit.metadata, dict)
        assert "section" in hit.metadata

    assert any("nist_access_review" in hit.source.lower() for hit in report.results)
