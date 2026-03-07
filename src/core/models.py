from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class NormalizedDocument(BaseModel):
    source: str
    doc_type: str
    title: str
    raw_text: str
    metadata: dict[str, object] = Field(default_factory=dict)
    ingested_at: datetime


class ChunkRecord(BaseModel):
    document_id: UUID
    chunk_index: int
    content: str
    token_count: int
    start_offset: int
    end_offset: int
    strategy: str
    metadata: dict[str, object] = Field(default_factory=dict)


class IngestionFailure(BaseModel):
    source: str
    reason_code: str
    detail: str


class IngestionReport(BaseModel):
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    failures: list[IngestionFailure] = Field(default_factory=list)


class ChunkingReport(BaseModel):
    processed_documents: int = 0
    chunks_created: int = 0
    failed_documents: int = 0
    failures: list[IngestionFailure] = Field(default_factory=list)


class ChunkPreview(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_index: int
    content_preview: str
    start_offset: int
    end_offset: int
    token_count: int
    metadata: dict[str, object]


class EmbeddingReport(BaseModel):
    processed_chunks: int = 0
    embedded_chunks: int = 0
    skipped_chunks: int = 0
    failed_chunks: int = 0
    failures: list[IngestionFailure] = Field(default_factory=list)


class VectorRetrievalHit(BaseModel):
    chunk_id: UUID
    document_id: UUID
    source: str
    title: str
    score: float
    content_preview: str
    metadata: dict[str, object]


class VectorRetrievalReport(BaseModel):
    query: str
    top_k: int
    results: list[VectorRetrievalHit] = Field(default_factory=list)
