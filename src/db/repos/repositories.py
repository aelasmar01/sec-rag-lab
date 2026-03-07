from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Protocol
from uuid import UUID

from sqlalchemy.orm import Session

from src.core.models import ChunkRecord, NormalizedDocument
from src.db.models import Chunk, Document


class DocumentRepoProtocol(Protocol):
    def upsert_document(
        self, payload: NormalizedDocument, checksum: str, status: str = "ingested"
    ) -> Document: ...

    def get_by_source(self, source: str) -> Document | None: ...


class ChunkRepoProtocol(Protocol):
    def replace_for_document(
        self, document_id: UUID, chunks: Iterable[ChunkRecord]
    ) -> list[Chunk]: ...


class QueryRunRepoStub(Protocol):
    def create_query_run(self) -> None:
        """Placeholder for future query run persistence."""


class EntityRepoStub(Protocol):
    def upsert_entity(self) -> None:
        """Placeholder for future entity persistence."""


class EvaluationRepoStub(Protocol):
    def write_evaluation(self) -> None:
        """Placeholder for future evaluation persistence."""


def normalize_source_path(source: str, separator: str = "/") -> str:
    collapsed = re.sub(r"[\\/]+", "/", source.strip())
    if separator == "\\":
        return collapsed.replace("/", "\\")
    return collapsed


def source_path_variants(source: str) -> set[str]:
    normalized_posix = normalize_source_path(source, separator="/")
    normalized_windows = normalize_source_path(source, separator="\\")
    return {
        source,
        normalized_posix,
        normalized_windows,
    }


class DocumentRepository:
    def __init__(self, session: Session):
        self._session = session

    def upsert_document(
        self, payload: NormalizedDocument, checksum: str, status: str = "ingested"
    ) -> Document:
        canonical_source = normalize_source_path(payload.source, separator="/")
        existing = self.get_by_source(canonical_source)
        if existing is None:
            document = Document(
                source=canonical_source,
                title=payload.title,
                doc_type=payload.doc_type,
                raw_text=payload.raw_text,
                checksum=checksum,
                ingest_status=status,
                metadata_json=payload.metadata,
                ingested_at=payload.ingested_at,
            )
            self._session.add(document)
            self._session.flush()
            return document

        existing.source = canonical_source
        existing.title = payload.title
        existing.doc_type = payload.doc_type
        existing.raw_text = payload.raw_text
        existing.checksum = checksum
        existing.ingest_status = status
        existing.metadata_json = payload.metadata
        existing.ingested_at = payload.ingested_at
        self._session.flush()
        return existing

    def get_by_source(self, source: str) -> Document | None:
        variants = source_path_variants(source)
        return (
            self._session.query(Document)
            .filter(Document.source.in_(variants))
            .order_by(Document.ingested_at.desc())
            .first()
        )

    def get_by_id(self, document_id: UUID) -> Document | None:
        return self._session.query(Document).filter(Document.id == document_id).one_or_none()

    def list_documents(self, limit: int = 100) -> list[Document]:
        return (
            self._session.query(Document).order_by(Document.ingested_at.desc()).limit(limit).all()
        )


class ChunkRepository:
    def __init__(self, session: Session):
        self._session = session

    def replace_for_document(self, document_id: UUID, chunks: Iterable[ChunkRecord]) -> list[Chunk]:
        self._session.query(Chunk).filter(Chunk.document_id == document_id).delete()

        rows: list[Chunk] = []
        for chunk in chunks:
            row = Chunk(
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                token_count=chunk.token_count,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                strategy=chunk.strategy,
                metadata_json=chunk.metadata,
            )
            self._session.add(row)
            rows.append(row)

        self._session.flush()
        return rows

    def list_for_document(self, document_id: UUID, limit: int = 50) -> list[Chunk]:
        return (
            self._session.query(Chunk)
            .filter(Chunk.document_id == document_id)
            .order_by(Chunk.chunk_index.asc())
            .limit(limit)
            .all()
        )


class QueryRunRepository:
    def __init__(self, session: Session):
        self._session = session

    def create_query_run(self) -> None:
        raise NotImplementedError("Query run persistence is planned in a later issue.")


class EntityRepository:
    def __init__(self, session: Session):
        self._session = session

    def upsert_entity(self) -> None:
        raise NotImplementedError("Entity persistence is planned in a later issue.")


class EvaluationRepository:
    def __init__(self, session: Session):
        self._session = session

    def write_evaluation(self) -> None:
        raise NotImplementedError("Evaluation persistence is planned in a later issue.")
