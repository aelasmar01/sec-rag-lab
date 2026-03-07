from __future__ import annotations

from dataclasses import dataclass

from src.core.models import RerankMovement, RerankSummary, RetrievalHit, RetrievalReport
from src.retrieval.interfaces import Reranker
from src.retrieval.keyword import tokenize


@dataclass
class TokenOverlapReranker:
    provider: str = "token-overlap"
    model_name: str = "token-overlap-v1"

    def score(self, query: str, passages: list[str]) -> list[float]:
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return [0.0 for _ in passages]

        scores: list[float] = []
        for passage in passages:
            passage_tokens = set(tokenize(passage))
            overlap_count = len(query_tokens.intersection(passage_tokens))
            overlap_ratio = overlap_count / max(1, len(query_tokens))
            scores.append(overlap_ratio)
        return scores


def build_reranker(provider: str = "token-overlap", model_name: str | None = None) -> Reranker:
    normalized = provider.strip().lower()
    if normalized == "token-overlap":
        return TokenOverlapReranker(model_name=model_name or "token-overlap-v1")
    raise ValueError(f"Unsupported reranker provider: {provider}")


class RerankService:
    def __init__(self, reranker: Reranker):
        self._reranker = reranker

    def apply(self, query: str, report: RetrievalReport, top_n: int) -> RetrievalReport:
        if top_n <= 0 or not report.results:
            return report.model_copy(
                update={
                    "rerank": RerankSummary(
                        applied=False,
                        provider=self._reranker.provider,
                        model_name=self._reranker.model_name,
                        top_n=0,
                        moved_count=0,
                    )
                }
            )

        capped = min(top_n, len(report.results))
        base_hits = list(report.results)
        pre_rank_map = {str(hit.chunk_id): hit.rank for hit in base_hits}

        candidates = base_hits[:capped]
        passages = [f"{hit.title}\n{hit.content_preview}" for hit in candidates]
        scores = self._reranker.score(query=query, passages=passages)
        if len(scores) != len(candidates):
            raise ValueError(
                "Reranker returned invalid score count. "
                f"expected={len(candidates)} actual={len(scores)}"
            )

        by_chunk_score = {
            str(hit.chunk_id): score for hit, score in zip(candidates, scores, strict=True)
        }

        ranked_candidates = [
            hit
            for hit, _ in sorted(
                zip(candidates, scores, strict=True),
                key=lambda item: (-item[1], item[0].rank),
            )
        ]
        merged_hits = ranked_candidates + base_hits[capped:]

        movements: list[RerankMovement] = []
        reranked_hits: list[RetrievalHit] = []
        for rank, hit in enumerate(merged_hits, start=1):
            key = str(hit.chunk_id)
            pre_rank = pre_rank_map[key]
            post_rank = rank
            rerank_score = by_chunk_score.get(key, hit.score)

            metadata = dict(hit.metadata)
            metadata["rerank"] = {
                "provider": self._reranker.provider,
                "model_name": self._reranker.model_name,
                "score": rerank_score,
                "top_n": capped,
            }

            reranked_hit = hit.model_copy(
                update={
                    "rank": rank,
                    "metadata": metadata,
                    "pre_rerank_rank": pre_rank,
                    "post_rerank_rank": post_rank,
                }
            )
            reranked_hits.append(reranked_hit)

            if pre_rank != post_rank:
                movements.append(
                    RerankMovement(
                        chunk_id=hit.chunk_id,
                        source=hit.source,
                        title=hit.title,
                        pre_rank=pre_rank,
                        post_rank=post_rank,
                        rank_delta=pre_rank - post_rank,
                        rerank_score=rerank_score,
                    )
                )

        summary = RerankSummary(
            applied=True,
            provider=self._reranker.provider,
            model_name=self._reranker.model_name,
            top_n=capped,
            moved_count=len(movements),
            movements=movements,
        )

        return report.model_copy(update={"results": reranked_hits, "rerank": summary})
