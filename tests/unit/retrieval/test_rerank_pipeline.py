from __future__ import annotations

from uuid import uuid4

import pytest
from src.core.models import RetrievalHit, RetrievalReport
from src.retrieval.rerank import RerankService, build_reranker


def _build_hit(rank: int, content_preview: str) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=uuid4(),
        document_id=uuid4(),
        source=f"doc-{rank}",
        title=f"title-{rank}",
        score=0.5,
        rank=rank,
        retriever="vector",
        content_preview=content_preview,
        metadata={},
        pre_rerank_rank=rank,
        post_rerank_rank=rank,
    )


def test_build_reranker_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported reranker provider"):
        build_reranker(provider="unknown")


def test_rerank_service_reorders_hits_and_tracks_rank_movement() -> None:
    hits = [
        _build_hit(rank=1, content_preview="generic cloud guidance"),
        _build_hit(
            rank=2,
            content_preview="privileged access review quarterly cadence and evidence",
        ),
    ]
    report = RetrievalReport(
        query="privileged access review quarterly", mode="vector", top_k=2, results=hits
    )

    reranker = build_reranker(provider="token-overlap")
    reranked = RerankService(reranker=reranker).apply(
        query=report.query,
        report=report,
        top_n=2,
    )

    assert reranked.rerank is not None
    assert reranked.rerank.applied is True
    assert reranked.rerank.moved_count > 0
    assert reranked.results[0].source == "doc-2"
    assert reranked.results[0].pre_rerank_rank == 2
    assert reranked.results[0].post_rerank_rank == 1
