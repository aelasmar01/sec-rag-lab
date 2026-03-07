from __future__ import annotations

import re

from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from src.core.models import RetrievalHit, RetrievalReport
from src.db.repos import ChunkRepository

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_PATTERN.findall(text)]


class KeywordRetriever:
    def __init__(self, session: Session):
        self._chunk_repo = ChunkRepository(session)

    def retrieve(
        self,
        query: str,
        top_k: int,
        source: str | None = None,
        corpus_limit: int = 5000,
    ) -> RetrievalReport:
        query_tokens = tokenize(query)
        if not query_tokens:
            return RetrievalReport(query=query, mode="keyword", top_k=top_k, results=[])

        rows = self._chunk_repo.list_chunk_documents(limit=corpus_limit, source=source)
        if not rows:
            return RetrievalReport(query=query, mode="keyword", top_k=top_k, results=[])

        corpus_tokens = [tokenize(chunk.content) for chunk, _ in rows]
        bm25 = BM25Okapi(corpus_tokens)
        scores = list(bm25.get_scores(query_tokens))

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )[:top_k]

        max_score = max(scores) if scores else 1.0
        normalizer = max_score if max_score > 0 else 1.0

        results: list[RetrievalHit] = []
        for rank, index in enumerate(ranked_indices, start=1):
            chunk, document = rows[index]
            raw_score = float(scores[index])
            normalized = max(0.0, raw_score / normalizer)
            results.append(
                RetrievalHit(
                    chunk_id=chunk.id,
                    document_id=document.id,
                    source=document.source,
                    title=document.title,
                    score=normalized,
                    rank=rank,
                    retriever="keyword",
                    content_preview=chunk.content[:220],
                    metadata=chunk.metadata_json,
                )
            )

        return RetrievalReport(query=query, mode="keyword", top_k=top_k, results=results)
