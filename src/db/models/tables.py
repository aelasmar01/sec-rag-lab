from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector  # type: ignore[import-untyped]
from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON, Uuid

from src.db.base import Base

JSON_TYPE = JSON().with_variant(JSONB, "postgresql")


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        server_default=func.now(),
    )


class Document(TimestampMixin, Base):
    __tablename__ = "documents"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    source: Mapped[str] = mapped_column(String(1024), nullable=False, unique=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    doc_type: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    checksum: Mapped[str] = mapped_column(String(128), nullable=False)
    ingest_status: Mapped[str] = mapped_column(String(32), nullable=False, default="ingested")
    metadata_json: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSON_TYPE, nullable=False, default=dict
    )
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_documents_doc_type", "doc_type"),
        Index("ix_documents_checksum", "checksum"),
        Index("ix_documents_ingested_at", "ingested_at"),
    )


class Chunk(TimestampMixin, Base):
    __tablename__ = "chunks"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        Uuid,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    metadata_json: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSON_TYPE, nullable=False, default=dict
    )

    document: Mapped[Document] = relationship(back_populates="chunks")
    chunk_embedding: Mapped[ChunkEmbedding | None] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
        uselist=False,
    )
    embedding_metadata: Mapped[list[EmbeddingMetadata]] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_chunks_document_index"),
        Index("ix_chunks_document_id", "document_id"),
    )


class ChunkEmbedding(TimestampMixin, Base):
    __tablename__ = "chunk_embeddings"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    chunk_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("chunks.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(3072), nullable=False)
    metadata_json: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSON_TYPE, nullable=False, default=dict
    )

    chunk: Mapped[Chunk] = relationship(back_populates="chunk_embedding")

    __table_args__ = (
        Index("ix_chunk_embeddings_chunk_id", "chunk_id"),
        Index("ix_chunk_embeddings_provider_model", "provider", "model_name"),
    )


class EmbeddingMetadata(TimestampMixin, Base):
    __tablename__ = "embedding_metadata"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    chunk_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("chunks.id", ondelete="CASCADE"), nullable=False
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_store_ref: Mapped[str] = mapped_column(String(256), nullable=False)
    metadata_json: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSON_TYPE, nullable=False, default=dict
    )

    chunk: Mapped[Chunk] = relationship(back_populates="embedding_metadata")

    __table_args__ = (Index("ix_embedding_metadata_chunk_id", "chunk_id"),)


class Entity(TimestampMixin, Base):
    __tablename__ = "entities"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False)
    canonical_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    metadata_json: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSON_TYPE, nullable=False, default=dict
    )

    source_relationships: Mapped[list[RelationshipRecord]] = relationship(
        back_populates="source_entity",
        foreign_keys="RelationshipRecord.source_entity_id",
    )
    target_relationships: Mapped[list[RelationshipRecord]] = relationship(
        back_populates="target_entity",
        foreign_keys="RelationshipRecord.target_entity_id",
    )

    __table_args__ = (
        UniqueConstraint("name", "entity_type", name="uq_entities_name_type"),
        Index("ix_entities_name", "name"),
    )


class RelationshipRecord(TimestampMixin, Base):
    __tablename__ = "relationships"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    source_entity_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("entities.id", ondelete="CASCADE"), nullable=False
    )
    target_entity_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("entities.id", ondelete="CASCADE"), nullable=False
    )
    relation_type: Mapped[str] = mapped_column(String(64), nullable=False)
    weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    evidence_chunk_id: Mapped[UUID | None] = mapped_column(
        Uuid, ForeignKey("chunks.id", ondelete="SET NULL"), nullable=True
    )
    metadata_json: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSON_TYPE, nullable=False, default=dict
    )

    source_entity: Mapped[Entity] = relationship(
        back_populates="source_relationships",
        foreign_keys=[source_entity_id],
    )
    target_entity: Mapped[Entity] = relationship(
        back_populates="target_relationships",
        foreign_keys=[target_entity_id],
    )

    __table_args__ = (
        Index("ix_relationships_source_entity_id", "source_entity_id"),
        Index("ix_relationships_target_entity_id", "target_entity_id"),
        Index("ix_relationships_relation_type", "relation_type"),
    )


class QueryRun(TimestampMixin, Base):
    __tablename__ = "query_runs"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_query: Mapped[str | None] = mapped_column(Text, nullable=True)
    selected_strategy: Mapped[str | None] = mapped_column(String(64), nullable=True)
    routing_rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(10, 4), nullable=True)
    metadata_json: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSON_TYPE, nullable=False, default=dict
    )

    retrieval_results: Mapped[list[RetrievalResult]] = relationship(
        back_populates="query_run",
        cascade="all, delete-orphan",
    )
    evaluations: Mapped[list[AnswerEvaluation]] = relationship(
        back_populates="query_run",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_query_runs_selected_strategy", "selected_strategy"),
        Index("ix_query_runs_status", "status"),
    )


class RetrievalResult(TimestampMixin, Base):
    __tablename__ = "retrieval_results"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    query_run_id: Mapped[UUID] = mapped_column(
        Uuid,
        ForeignKey("query_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_id: Mapped[UUID | None] = mapped_column(
        Uuid, ForeignKey("chunks.id", ondelete="SET NULL"), nullable=True
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    retriever: Mapped[str] = mapped_column(String(64), nullable=False)
    pre_rerank_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    post_rerank_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSON_TYPE, nullable=False, default=dict
    )

    query_run: Mapped[QueryRun] = relationship(back_populates="retrieval_results")

    __table_args__ = (
        Index("ix_retrieval_results_query_run_id", "query_run_id"),
        Index("ix_retrieval_results_chunk_id", "chunk_id"),
    )


class AnswerEvaluation(TimestampMixin, Base):
    __tablename__ = "answer_evaluations"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    query_run_id: Mapped[UUID] = mapped_column(
        Uuid,
        ForeignKey("query_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    metric_name: Mapped[str] = mapped_column(String(128), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    evaluator: Mapped[str] = mapped_column(String(128), nullable=False)
    metric_metadata_json: Mapped[dict[str, object]] = mapped_column(
        "metric_metadata",
        JSON_TYPE,
        nullable=False,
        default=dict,
    )

    query_run: Mapped[QueryRun] = relationship(back_populates="evaluations")

    __table_args__ = (
        Index("ix_answer_evaluations_query_run_id", "query_run_id"),
        Index("ix_answer_evaluations_metric_name", "metric_name"),
    )
