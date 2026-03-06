from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from src.core.models import ChunkingReport, ChunkPreview, ChunkRecord, IngestionFailure
from src.db.repos import ChunkRepository, DocumentRepository
from src.ingestion.chunking import fixed_token_chunk, section_aware_chunk


class ChunkingService:
    def __init__(self, session: Session, chunk_size: int, chunk_overlap: int):
        self._session = session
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._document_repo = DocumentRepository(session)
        self._chunk_repo = ChunkRepository(session)

    def chunk_documents(
        self,
        strategy: str,
        limit: int = 100,
        source: str | None = None,
    ) -> ChunkingReport:
        report = ChunkingReport()

        if source:
            document = self._document_repo.get_by_source(source)
            documents = [document] if document is not None else []
        else:
            documents = self._document_repo.list_documents(limit=limit)

        if not documents:
            report.failures.append(
                IngestionFailure(
                    source=source or "*",
                    reason_code="document_not_found",
                    detail="No matching documents available for chunking.",
                )
            )
            report.failed_documents += 1
            return report

        for document in documents:
            if document is None:
                continue

            try:
                candidates = self._chunk_with_strategy(
                    strategy=strategy, text=document.raw_text, metadata={}
                )

                chunk_records = [
                    ChunkRecord(
                        document_id=document.id,
                        chunk_index=index,
                        content=candidate.content,
                        token_count=candidate.token_count,
                        start_offset=candidate.start_offset,
                        end_offset=candidate.end_offset,
                        strategy=strategy,
                        metadata={
                            "title": document.title,
                            "source": document.source,
                            "section": candidate.metadata.get("section", "full_document"),
                            "tags": document.metadata_json.get("tags", []),
                            "document_type": document.doc_type,
                            "range": {
                                "start": candidate.start_offset,
                                "end": candidate.end_offset,
                            },
                            "strategy_config": {
                                "strategy": strategy,
                                "chunk_size": self._chunk_size,
                                "chunk_overlap": self._chunk_overlap,
                            },
                        },
                    )
                    for index, candidate in enumerate(candidates)
                ]

                self._chunk_repo.replace_for_document(document.id, chunk_records)
                report.processed_documents += 1
                report.chunks_created += len(chunk_records)
            except Exception as exc:  # pragma: no cover - safety fallback
                report.failed_documents += 1
                report.failures.append(
                    IngestionFailure(
                        source=document.source,
                        reason_code="chunking_error",
                        detail=str(exc),
                    )
                )

        return report

    def preview_chunks(
        self,
        limit: int,
        source: str | None = None,
        document_id: UUID | None = None,
    ) -> list[ChunkPreview]:
        if source is None and document_id is None:
            raise ValueError("Either source or document_id must be provided.")

        if source is not None:
            document = self._document_repo.get_by_source(source)
        else:
            document = self._document_repo.get_by_id(document_id) if document_id else None

        if document is None:
            return []

        chunks = self._chunk_repo.list_for_document(document.id, limit=limit)
        previews: list[ChunkPreview] = []
        for chunk in chunks:
            previews.append(
                ChunkPreview(
                    chunk_index=chunk.chunk_index,
                    content_preview=chunk.content[:180],
                    start_offset=chunk.start_offset,
                    end_offset=chunk.end_offset,
                    token_count=chunk.token_count,
                    metadata=chunk.metadata_json,
                )
            )
        return previews

    def _chunk_with_strategy(
        self,
        strategy: str,
        text: str,
        metadata: dict[str, object],
    ) -> list:
        normalized = strategy.lower().strip()
        if normalized == "fixed-token":
            return fixed_token_chunk(
                text=text,
                chunk_size=self._chunk_size,
                overlap=self._chunk_overlap,
                metadata=metadata,
            )
        if normalized == "section-aware":
            return section_aware_chunk(
                text=text,
                chunk_size=self._chunk_size,
                overlap=self._chunk_overlap,
                metadata=metadata,
            )
        raise ValueError(f"Unsupported chunking strategy: {strategy}")
