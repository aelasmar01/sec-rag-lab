from __future__ import annotations

import re
from collections.abc import Iterable
from decimal import Decimal
from typing import Protocol
from uuid import UUID

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from src.core.models import ChunkRecord, NormalizedDocument, RetrievalHit
from src.db.models import (
    AnswerEvaluation,
    Chunk,
    ChunkEmbedding,
    Document,
    EmbeddingMetadata,
    QueryRun,
    RetrievalResult,
)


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
    def create_query_run(
        self,
        query_text: str,
        normalized_query: str | None,
        selected_strategy: str | None,
        routing_rationale: str | None,
        status: str,
        metadata: dict[str, object] | None,
    ) -> QueryRun: ...

    def replace_retrieval_results(
        self,
        query_run_id: UUID,
        hits: list[RetrievalHit],
    ) -> list[RetrievalResult]: ...

    def update_query_run(
        self,
        query_run_id: UUID,
        status: str | None = None,
        latency_ms: int | None = None,
        cost_usd: Decimal | None = None,
        metadata: dict[str, object] | None = None,
        merge_metadata: bool = True,
    ) -> QueryRun: ...


class EntityRepoStub(Protocol):
    def upsert_entity(self) -> None:
        """Placeholder for future entity persistence."""


class EvaluationRepoStub(Protocol):
    def write_evaluation(
        self,
        query_run_id: UUID,
        metric_name: str,
        metric_value: float,
        evaluator: str,
        metric_metadata: dict[str, object] | None = None,
    ) -> AnswerEvaluation: ...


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

    def get_by_id(self, chunk_id: UUID) -> Chunk | None:
        return self._session.query(Chunk).filter(Chunk.id == chunk_id).one_or_none()

    def list_chunks(
        self,
        limit: int,
        source: str | None = None,
        only_without_embeddings: bool = False,
    ) -> list[Chunk]:
        statement: Select[tuple[Chunk]] = select(Chunk).join(
            Document, Chunk.document_id == Document.id
        )

        if source is not None:
            statement = statement.filter(Document.source.in_(source_path_variants(source)))

        if only_without_embeddings:
            statement = statement.outerjoin(
                ChunkEmbedding,
                ChunkEmbedding.chunk_id == Chunk.id,
            ).filter(ChunkEmbedding.id.is_(None))

        statement = statement.order_by(Chunk.created_at.asc()).limit(limit)
        return list(self._session.scalars(statement).all())

    def list_chunk_documents(
        self,
        limit: int,
        source: str | None = None,
    ) -> list[tuple[Chunk, Document]]:
        statement: Select[tuple[Chunk, Document]] = select(Chunk, Document).join(
            Document,
            Chunk.document_id == Document.id,
        )

        if source is not None:
            statement = statement.filter(Document.source.in_(source_path_variants(source)))

        statement = statement.order_by(Chunk.created_at.asc()).limit(limit)
        rows = list(self._session.execute(statement).all())
        return [(chunk, document) for chunk, document in rows]


class VectorEmbeddingRepository:
    def __init__(self, session: Session):
        self._session = session

    def upsert_embedding(
        self,
        chunk_id: UUID,
        vector: list[float],
        provider: str,
        model_name: str,
        dimensions: int,
        metadata: dict[str, object] | None = None,
    ) -> ChunkEmbedding:
        existing = (
            self._session.query(ChunkEmbedding)
            .filter(ChunkEmbedding.chunk_id == chunk_id)
            .one_or_none()
        )

        payload_metadata = metadata or {}
        if existing is None:
            existing = ChunkEmbedding(
                chunk_id=chunk_id,
                embedding=vector,
                provider=provider,
                model_name=model_name,
                dimensions=dimensions,
                metadata_json=payload_metadata,
            )
            self._session.add(existing)
            self._session.flush()
        else:
            existing.embedding = vector
            existing.provider = provider
            existing.model_name = model_name
            existing.dimensions = dimensions
            existing.metadata_json = payload_metadata
            self._session.flush()

        self._session.query(EmbeddingMetadata).filter(
            EmbeddingMetadata.chunk_id == chunk_id
        ).delete()
        self._session.add(
            EmbeddingMetadata(
                chunk_id=chunk_id,
                provider=provider,
                model_name=model_name,
                dimensions=dimensions,
                vector_store_ref=str(existing.id),
                metadata_json=payload_metadata,
            )
        )
        self._session.flush()

        return existing

    def retrieve_similar(
        self,
        query_vector: list[float],
        top_k: int,
        source: str | None = None,
    ) -> list[tuple[Chunk, Document, float]]:
        distance = ChunkEmbedding.embedding.cosine_distance(query_vector)

        statement = (
            select(Chunk, Document, distance)
            .join(ChunkEmbedding, ChunkEmbedding.chunk_id == Chunk.id)
            .join(Document, Chunk.document_id == Document.id)
        )

        if source is not None:
            statement = statement.filter(Document.source.in_(source_path_variants(source)))

        statement = statement.order_by(distance.asc()).limit(top_k)

        rows = list(self._session.execute(statement).all())
        results: list[tuple[Chunk, Document, float]] = []
        for chunk, document, raw_distance in rows:
            similarity = max(0.0, 1.0 - float(raw_distance))
            results.append((chunk, document, similarity))
        return results


class QueryRunRepository:
    def __init__(self, session: Session):
        self._session = session

    def create_query_run(
        self,
        query_text: str,
        normalized_query: str | None = None,
        selected_strategy: str | None = None,
        routing_rationale: str | None = None,
        status: str = "completed",
        metadata: dict[str, object] | None = None,
    ) -> QueryRun:
        row = QueryRun(
            query_text=query_text,
            normalized_query=normalized_query,
            selected_strategy=selected_strategy,
            routing_rationale=routing_rationale,
            status=status,
            metadata_json=metadata or {},
        )
        self._session.add(row)
        self._session.flush()
        return row

    def replace_retrieval_results(
        self,
        query_run_id: UUID,
        hits: list[RetrievalHit],
    ) -> list[RetrievalResult]:
        self._session.query(RetrievalResult).filter(
            RetrievalResult.query_run_id == query_run_id
        ).delete()

        rows: list[RetrievalResult] = []
        for hit in hits:
            row = RetrievalResult(
                query_run_id=query_run_id,
                chunk_id=hit.chunk_id,
                rank=hit.rank,
                score=hit.score,
                retriever=hit.retriever,
                pre_rerank_rank=hit.pre_rerank_rank
                if hit.pre_rerank_rank is not None
                else hit.rank,
                post_rerank_rank=(
                    hit.post_rerank_rank if hit.post_rerank_rank is not None else hit.rank
                ),
                metadata_json=hit.metadata,
            )
            self._session.add(row)
            rows.append(row)

        self._session.flush()
        return rows

    def list_retrieval_results(self, query_run_id: UUID) -> list[RetrievalResult]:
        return (
            self._session.query(RetrievalResult)
            .filter(RetrievalResult.query_run_id == query_run_id)
            .order_by(RetrievalResult.rank.asc())
            .all()
        )

    def get_by_id(self, query_run_id: UUID) -> QueryRun | None:
        return self._session.query(QueryRun).filter(QueryRun.id == query_run_id).one_or_none()

    def update_query_run(
        self,
        query_run_id: UUID,
        status: str | None = None,
        latency_ms: int | None = None,
        cost_usd: Decimal | None = None,
        metadata: dict[str, object] | None = None,
        merge_metadata: bool = True,
    ) -> QueryRun:
        row = self.get_by_id(query_run_id)
        if row is None:
            raise ValueError(f"QueryRun not found for id={query_run_id}")

        if status is not None:
            row.status = status
        if latency_ms is not None:
            row.latency_ms = latency_ms
        if cost_usd is not None:
            row.cost_usd = cost_usd

        if metadata is not None:
            if merge_metadata:
                merged_metadata = dict(row.metadata_json)
                merged_metadata.update(metadata)
                row.metadata_json = merged_metadata
            else:
                row.metadata_json = metadata

        self._session.flush()
        return row


class EntityRepository:
    def __init__(self, session: Session):
        self._session = session

    def upsert_entity(self) -> None:
        raise NotImplementedError("Entity persistence is planned in a later issue.")


class EvaluationRepository:
    def __init__(self, session: Session):
        self._session = session

    def write_evaluation(
        self,
        query_run_id: UUID,
        metric_name: str,
        metric_value: float,
        evaluator: str,
        metric_metadata: dict[str, object] | None = None,
    ) -> AnswerEvaluation:
        row = AnswerEvaluation(
            query_run_id=query_run_id,
            metric_name=metric_name,
            metric_value=metric_value,
            evaluator=evaluator,
            metric_metadata_json=metric_metadata or {},
        )
        self._session.add(row)
        self._session.flush()
        return row

    def list_for_query_run(self, query_run_id: UUID) -> list[AnswerEvaluation]:
        return (
            self._session.query(AnswerEvaluation)
            .filter(AnswerEvaluation.query_run_id == query_run_id)
            .order_by(AnswerEvaluation.created_at.asc())
            .all()
        )
