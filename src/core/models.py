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


class RetrievalHit(BaseModel):
    chunk_id: UUID
    document_id: UUID
    source: str
    title: str
    score: float
    rank: int
    retriever: str
    content_preview: str
    metadata: dict[str, object]
    pre_rerank_rank: int | None = None
    post_rerank_rank: int | None = None


class RerankMovement(BaseModel):
    chunk_id: UUID
    source: str
    title: str
    pre_rank: int
    post_rank: int
    rank_delta: int
    rerank_score: float


class RerankSummary(BaseModel):
    applied: bool = False
    provider: str | None = None
    model_name: str | None = None
    top_n: int = 0
    moved_count: int = 0
    movements: list[RerankMovement] = Field(default_factory=list)


class RetrievalReport(BaseModel):
    query: str
    mode: str
    top_k: int
    results: list[RetrievalHit] = Field(default_factory=list)
    query_run_id: UUID | None = None
    rerank: RerankSummary | None = None


class RetrievalBenchmarkCase(BaseModel):
    case_id: str
    query: str
    expected_source_substring: str


class RetrievalBenchmarkCaseResult(BaseModel):
    case_id: str
    query: str
    expected_source_substring: str
    vector_hit: bool
    hybrid_hit: bool
    vector_top_sources: list[str]
    hybrid_top_sources: list[str]


class RetrievalBenchmarkReport(BaseModel):
    top_k: int
    total_cases: int
    vector_hits: int
    hybrid_hits: int
    vector_recall_at_k: float
    hybrid_recall_at_k: float
    hybrid_improved_cases: list[str] = Field(default_factory=list)
    cases: list[RetrievalBenchmarkCaseResult] = Field(default_factory=list)
