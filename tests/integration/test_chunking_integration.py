from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.orm import Session
from src.db.models import Chunk, Document
from src.db.repos import ChunkRepository, DocumentRepository
from src.ingestion.pipelines import ChunkingService, IngestionService


@pytest.mark.integration
def test_chunking_persists_metadata_rich_chunks(db_session: Session) -> None:
    db_session.query(Chunk).delete()
    db_session.query(Document).delete()
    db_session.commit()

    ingest_service = IngestionService(session=db_session, min_text_length=10)
    ingest_service.ingest_path(input_path=Path("data/raw"), dry_run=False)

    chunk_service = ChunkingService(session=db_session, chunk_size=50, chunk_overlap=10)
    report = chunk_service.chunk_documents(strategy="section-aware", limit=50)
    db_session.commit()

    assert report.processed_documents >= 3
    assert report.chunks_created > 0

    document = DocumentRepository(db_session).get_by_source("data/raw/nist_access_review.md")
    assert document is not None

    chunks = ChunkRepository(db_session).list_for_document(document.id, limit=5)
    assert chunks
    first = chunks[0]
    assert "title" in first.metadata_json
    assert "source" in first.metadata_json
    assert "section" in first.metadata_json
    assert "document_type" in first.metadata_json
    assert "range" in first.metadata_json
