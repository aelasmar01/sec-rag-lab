from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy.orm import Session
from src.core.models import NormalizedDocument
from src.db.repos import DocumentRepository


@pytest.mark.integration
def test_document_repository_upsert(db_session: Session) -> None:
    repo = DocumentRepository(db_session)
    payload = NormalizedDocument(
        source="tests://doc-1",
        doc_type="markdown",
        title="Doc 1",
        raw_text="sample text",
        metadata={"source": "tests"},
        ingested_at=datetime.now(UTC),
    )

    row = repo.upsert_document(payload=payload, checksum="abc123")
    db_session.commit()

    loaded = repo.get_by_source("tests://doc-1")
    assert loaded is not None
    assert loaded.id == row.id
    assert loaded.title == "Doc 1"
