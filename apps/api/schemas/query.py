from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=3)
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    source: str | None = None
    rerank: bool = True
    rerank_top_n: int = Field(default=10, ge=1, le=100)
    embedding_provider: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    answer_generator_provider: Literal["template", "openai"] = "template"
    answer_model: str | None = None


class CitationPayload(BaseModel):
    citation_id: str
    chunk_id: UUID
    source: str
    title: str
    score: float
    rank: int
    content_preview: str
    metadata: dict[str, object] = Field(default_factory=dict)


class RetrievalHitPayload(BaseModel):
    chunk_id: UUID
    document_id: UUID
    source: str
    title: str
    score: float
    rank: int
    retriever: str
    content_preview: str
    metadata: dict[str, object] = Field(default_factory=dict)
    pre_rerank_rank: int | None = None
    post_rerank_rank: int | None = None


class QueryResponse(BaseModel):
    query: str
    mode: str
    top_k: int
    answer: str
    query_run_id: UUID | None = None
    latency_ms: int
    generator_provider: str
    generator_model: str
    citations: list[CitationPayload] = Field(default_factory=list)
    retrieval_results: list[RetrievalHitPayload] = Field(default_factory=list)
