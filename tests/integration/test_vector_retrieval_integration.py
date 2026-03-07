from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.orm import Session
from src.db.models import Chunk, ChunkEmbedding, Document, EmbeddingMetadata
from src.ingestion.pipelines import ChunkingService, IngestionService
from src.retrieval.vector import HashEmbedder, VectorEmbeddingService, VectorRetriever


@pytest.mark.integration
def test_vector_embedding_and_retrieval(db_session: Session) -> None:
    db_session.query(EmbeddingMetadata).delete()
    db_session.query(ChunkEmbedding).delete()
    db_session.query(Chunk).delete()
    db_session.query(Document).delete()
    db_session.commit()

    ingest_service = IngestionService(session=db_session, min_text_length=10)
    ingest_service.ingest_path(input_path=Path("data/raw"), dry_run=False)

    chunk_service = ChunkingService(session=db_session, chunk_size=220, chunk_overlap=40)
    chunk_service.chunk_documents(strategy="section-aware", limit=100)

    embedder = HashEmbedder(dimensions=3072)
    embed_service = VectorEmbeddingService(session=db_session, embedder=embedder)
    embed_report = embed_service.embed_chunks(limit=500, batch_size=32, force=True)

    assert embed_report.embedded_chunks > 0

    retriever = VectorRetriever(session=db_session, embedder=embedder)
    report = retriever.retrieve(query="privileged access review frequency", top_k=3)

    assert report.results
    assert any("nist_access_review" in result.source for result in report.results)
