from __future__ import annotations

from time import perf_counter
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.core.models import RerankSummary, RetrievalHit, RetrievalReport
from src.db.repos import EvaluationRepository, QueryRunRepository
from src.rag.generation import AnswerGenerator, build_answer_generator, ensure_citation_markers
from src.retrieval.hybrid import RetrievalModeRunner
from src.retrieval.interfaces import Embedder
from src.retrieval.keyword import KeywordRetriever
from src.retrieval.rerank import RerankService, build_reranker
from src.retrieval.vector import VectorRetriever


class AnswerCitation(BaseModel):
    citation_id: str
    chunk_id: UUID
    source: str
    title: str
    score: float
    rank: int
    content_preview: str
    metadata: dict[str, object] = Field(default_factory=dict)


class AdvancedRagResult(BaseModel):
    query: str
    mode: str
    top_k: int
    answer: str
    query_run_id: UUID | None = None
    latency_ms: int
    generator_provider: str
    generator_model: str
    rerank: RerankSummary | None = None
    citations: list[AnswerCitation] = Field(default_factory=list)
    retrieval_results: list[RetrievalHit] = Field(default_factory=list)


class AdvancedRagPipeline:
    def __init__(
        self,
        mode_runner: RetrievalModeRunner,
        answer_generator: AnswerGenerator,
        query_repo: QueryRunRepository,
        evaluation_repo: EvaluationRepository,
        rerank_service: RerankService | None = None,
    ):
        self._mode_runner = mode_runner
        self._answer_generator = answer_generator
        self._query_repo = query_repo
        self._evaluation_repo = evaluation_repo
        self._rerank_service = rerank_service

    @property
    def answer_provider(self) -> str:
        return self._answer_generator.provider

    @property
    def answer_model(self) -> str:
        return self._answer_generator.model_name

    def run(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        source: str | None = None,
        rerank: bool = True,
        rerank_top_n: int = 10,
        persist_run: bool = True,
    ) -> AdvancedRagResult:
        started = perf_counter()
        query_run_id: UUID | None = None

        if persist_run:
            row = self._query_repo.create_query_run(
                query_text=query,
                normalized_query=query.lower().strip(),
                selected_strategy=mode,
                routing_rationale="advanced-rag-baseline",
                status="running",
                metadata={
                    "mode": mode,
                    "top_k": top_k,
                    "source": source,
                    "rerank_enabled": rerank,
                    "rerank_top_n": rerank_top_n,
                    "generator_provider": self._answer_generator.provider,
                    "generator_model": self._answer_generator.model_name,
                },
            )
            query_run_id = row.id

        try:
            retrieval = self._mode_runner.retrieve(
                mode=mode,
                query=query,
                top_k=top_k,
                source=source,
            )
            retrieval = _with_rank_trace(retrieval)

            if rerank and self._rerank_service is not None:
                retrieval = self._rerank_service.apply(
                    query=query,
                    report=retrieval,
                    top_n=rerank_top_n,
                )

            citations = _build_citations(retrieval.results)
            contexts = _build_contexts(citations=citations)
            answer = self._answer_generator.generate(query=query, contexts=contexts)
            answer = ensure_citation_markers(answer=answer, citation_count=len(citations))
            latency_ms = int((perf_counter() - started) * 1000)

            if query_run_id is not None:
                self._query_repo.replace_retrieval_results(
                    query_run_id=query_run_id,
                    hits=retrieval.results,
                )
                self._query_repo.update_query_run(
                    query_run_id=query_run_id,
                    status="completed",
                    latency_ms=latency_ms,
                    metadata={
                        "answer_preview": answer[:500],
                        "citation_count": len(citations),
                        "retrieved_chunk_count": len(retrieval.results),
                    },
                )
                evaluator = f"{self._answer_generator.provider}:{self._answer_generator.model_name}"
                self._evaluation_repo.write_evaluation(
                    query_run_id=query_run_id,
                    metric_name="citation_count",
                    metric_value=float(len(citations)),
                    evaluator=evaluator,
                    metric_metadata={"mode": mode},
                )
                self._evaluation_repo.write_evaluation(
                    query_run_id=query_run_id,
                    metric_name="retrieved_chunk_count",
                    metric_value=float(len(retrieval.results)),
                    evaluator=evaluator,
                    metric_metadata={"mode": mode},
                )

            return AdvancedRagResult(
                query=query,
                mode=retrieval.mode,
                top_k=top_k,
                answer=answer,
                query_run_id=query_run_id,
                latency_ms=latency_ms,
                generator_provider=self._answer_generator.provider,
                generator_model=self._answer_generator.model_name,
                rerank=retrieval.rerank,
                citations=citations,
                retrieval_results=retrieval.results,
            )
        except Exception as exc:
            if query_run_id is not None:
                self._query_repo.update_query_run(
                    query_run_id=query_run_id,
                    status="failed",
                    metadata={"error": str(exc)},
                )
            raise


def build_advanced_rag_pipeline(
    session: Session,
    embedder: Embedder,
    answer_generator_provider: str = "template",
    answer_model_name: str = "extractive-template-v1",
    openai_api_key: str = "",
    reranker_provider: str = "token-overlap",
) -> AdvancedRagPipeline:
    vector_retriever = VectorRetriever(session=session, embedder=embedder)
    keyword_retriever = KeywordRetriever(session=session)
    mode_runner = RetrievalModeRunner(
        vector_retriever=vector_retriever,
        keyword_retriever=keyword_retriever,
    )
    reranker = build_reranker(provider=reranker_provider)
    rerank_service = RerankService(reranker=reranker)
    answer_generator = build_answer_generator(
        provider=answer_generator_provider,
        model_name=answer_model_name,
        api_key=openai_api_key,
    )
    return AdvancedRagPipeline(
        mode_runner=mode_runner,
        answer_generator=answer_generator,
        query_repo=QueryRunRepository(session=session),
        evaluation_repo=EvaluationRepository(session=session),
        rerank_service=rerank_service,
    )


def _with_rank_trace(report: RetrievalReport) -> RetrievalReport:
    traced_hits: list[RetrievalHit] = []
    for hit in report.results:
        traced_hits.append(
            hit.model_copy(
                update={
                    "pre_rerank_rank": hit.rank,
                    "post_rerank_rank": hit.rank,
                }
            )
        )
    return report.model_copy(update={"results": traced_hits})


def _build_citations(hits: list[RetrievalHit]) -> list[AnswerCitation]:
    citations: list[AnswerCitation] = []
    for index, hit in enumerate(hits, start=1):
        citations.append(
            AnswerCitation(
                citation_id=f"C{index}",
                chunk_id=hit.chunk_id,
                source=hit.source,
                title=hit.title,
                score=hit.score,
                rank=hit.rank,
                content_preview=hit.content_preview,
                metadata=hit.metadata,
            )
        )
    return citations


def _build_contexts(citations: list[AnswerCitation]) -> list[str]:
    contexts: list[str] = []
    for citation in citations:
        contexts.append(
            
                f"title={citation.title}\n"
                f"source={citation.source}\n"
                f"rank={citation.rank}\n"
                f"score={citation.score:.4f}\n"
                f"excerpt={citation.content_preview}"
            
        )
    return contexts
