from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.orm import Session
from src.db.models import Document
from src.ingestion.pipelines import IngestionService


@pytest.mark.integration
def test_ingestion_persists_documents(db_session: Session) -> None:
    db_session.query(Document).delete()
    db_session.commit()

    service = IngestionService(session=db_session, min_text_length=10)
    report = service.ingest_path(input_path=Path("data/raw"), dry_run=False)
    db_session.commit()

    count = db_session.query(Document).count()

    assert report.processed >= 4
    assert count >= report.succeeded
    assert count >= 3
