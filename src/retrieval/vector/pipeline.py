from __future__ import annotations

from sqlalchemy.orm import Session

from src.core.models import (
    EmbeddingReport,
    IngestionFailure,
    VectorRetrievalHit,
    VectorRetrievalReport,
)
from src.db.repos import ChunkRepository, VectorEmbeddingRepository
from src.retrieval.interfaces import Embedder


class VectorEmbeddingService:
    def __init__(self, session: Session, embedder: Embedder):
        self._session = session
        self._embedder = embedder
        self._chunk_repo = ChunkRepository(session)
        self._vector_repo = VectorEmbeddingRepository(session)

    def embed_chunks(
        self,
        limit: int,
        batch_size: int,
        source: str | None = None,
        force: bool = False,
    ) -> EmbeddingReport:
        report = EmbeddingReport()
        chunks = self._chunk_repo.list_chunks(
            limit=limit,
            source=source,
            only_without_embeddings=not force,
        )

        report.processed_chunks = len(chunks)
        if not chunks:
            return report

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.content for chunk in batch]

            try:
                vectors = self._embedder.embed_texts(texts)
                if len(vectors) != len(batch):
                    raise ValueError(
                        "Embedding batch length mismatch. "
                        f"chunks={len(batch)} vectors={len(vectors)}"
                    )

                for chunk, vector in zip(batch, vectors, strict=True):
                    if len(vector) != self._embedder.dimensions:
                        raise ValueError(
                            "Vector length mismatch for chunk "
                            f"{chunk.id}. expected={self._embedder.dimensions} actual={len(vector)}"
                        )
                    self._vector_repo.upsert_embedding(
                        chunk_id=chunk.id,
                        vector=vector,
                        provider=self._embedder.provider,
                        model_name=self._embedder.model_name,
                        dimensions=self._embedder.dimensions,
                        metadata={
                            "source": chunk.metadata_json.get("source", ""),
                            "strategy": chunk.strategy,
                            "token_count": chunk.token_count,
                        },
                    )
                    report.embedded_chunks += 1

            except Exception as exc:
                report.failed_chunks += len(batch)
                for chunk in batch:
                    report.failures.append(
                        IngestionFailure(
                            source=str(chunk.id),
                            reason_code="embedding_error",
                            detail=str(exc),
                        )
                    )

        report.skipped_chunks = max(
            0, report.processed_chunks - report.embedded_chunks - report.failed_chunks
        )
        return report


class VectorRetriever:
    def __init__(self, session: Session, embedder: Embedder):
        self._session = session
        self._embedder = embedder
        self._vector_repo = VectorEmbeddingRepository(session)

    def retrieve(self, query: str, top_k: int, source: str | None = None) -> VectorRetrievalReport:
        vector = self._embedder.embed_query(query)
        rows = self._vector_repo.retrieve_similar(query_vector=vector, top_k=top_k, source=source)

        results = [
            VectorRetrievalHit(
                chunk_id=chunk.id,
                document_id=document.id,
                source=document.source,
                title=document.title,
                score=score,
                content_preview=chunk.content[:220],
                metadata=chunk.metadata_json,
            )
            for chunk, document, score in rows
        ]
        return VectorRetrievalReport(query=query, top_k=top_k, results=results)
