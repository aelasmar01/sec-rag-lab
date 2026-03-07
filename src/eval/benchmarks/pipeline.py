from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from src.eval.scorers import lexical_overlap_ratio, term_coverage_ratio, tokenize
from src.rag.advanced import AdvancedRagPipeline


class EvaluationBenchmarkCase(BaseModel):
    case_id: str
    query: str
    category: str
    expected_source_substring: str
    must_include_terms: list[str] = Field(default_factory=list)


class EvaluationCaseResult(BaseModel):
    case_id: str
    query: str
    category: str
    query_run_id: str | None = None
    retrieval_hit: bool
    citation_hit: bool
    citation_coverage: float
    faithfulness_proxy: float
    completeness_proxy: float
    latency_ms: int
    estimated_cost_usd: float
    top_sources: list[str] = Field(default_factory=list)
    answer_preview: str


class EvaluationCategorySummary(BaseModel):
    category: str
    case_count: int
    retrieval_hit_rate: float
    citation_hit_rate: float
    avg_latency_ms: float
    avg_faithfulness_proxy: float
    avg_citation_coverage: float
    avg_completeness_proxy: float


class EvaluationBenchmarkReport(BaseModel):
    dataset_path: str
    generated_at: datetime
    mode: str
    top_k: int
    rerank: bool
    rerank_top_n: int
    answer_provider: str
    answer_model: str
    total_cases: int
    retrieval_hit_rate: float
    citation_hit_rate: float
    avg_latency_ms: float
    avg_faithfulness_proxy: float
    avg_citation_coverage: float
    avg_completeness_proxy: float
    categories: list[EvaluationCategorySummary] = Field(default_factory=list)
    cases: list[EvaluationCaseResult] = Field(default_factory=list)


class AdvancedRagBenchmarkRunner:
    def __init__(self, pipeline: AdvancedRagPipeline):
        self._pipeline = pipeline

    @staticmethod
    def load_cases(dataset_path: Path) -> list[EvaluationBenchmarkCase]:
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("Evaluation benchmark dataset must be a JSON list.")
        return [EvaluationBenchmarkCase.model_validate(item) for item in payload]

    def run(
        self,
        cases: list[EvaluationBenchmarkCase],
        dataset_path: Path,
        mode: str,
        top_k: int,
        rerank: bool,
        rerank_top_n: int,
        persist_runs: bool = True,
    ) -> EvaluationBenchmarkReport:
        case_results: list[EvaluationCaseResult] = []

        for case in cases:
            run = self._pipeline.run(
                query=case.query,
                mode=mode,
                top_k=top_k,
                rerank=rerank,
                rerank_top_n=rerank_top_n,
                persist_run=persist_runs,
            )

            expected = case.expected_source_substring.lower()
            top_sources = [hit.source for hit in run.retrieval_results]
            retrieval_hit = any(expected in source.lower() for source in top_sources)
            citation_sources = [citation.source for citation in run.citations]
            citation_hits = [source for source in citation_sources if expected in source.lower()]
            citation_hit = len(citation_hits) > 0
            citation_coverage = (
                len(citation_hits) / len(citation_sources) if citation_sources else 0.0
            )

            evidence_text = " ".join(citation.content_preview for citation in run.citations)
            faithfulness = lexical_overlap_ratio(run.answer, evidence_text)
            completeness = term_coverage_ratio(run.answer, case.must_include_terms)
            estimated_cost = _estimate_cost_usd(run.answer, run.generator_provider)

            case_results.append(
                EvaluationCaseResult(
                    case_id=case.case_id,
                    query=case.query,
                    category=case.category,
                    query_run_id=str(run.query_run_id) if run.query_run_id else None,
                    retrieval_hit=retrieval_hit,
                    citation_hit=citation_hit,
                    citation_coverage=citation_coverage,
                    faithfulness_proxy=faithfulness,
                    completeness_proxy=completeness,
                    latency_ms=run.latency_ms,
                    estimated_cost_usd=estimated_cost,
                    top_sources=top_sources,
                    answer_preview=run.answer[:300],
                )
            )

        return _aggregate_report(
            dataset_path=str(dataset_path),
            mode=mode,
            top_k=top_k,
            rerank=rerank,
            rerank_top_n=rerank_top_n,
            answer_provider=self._pipeline.answer_provider,
            answer_model=self._pipeline.answer_model,
            case_results=case_results,
        )


def _aggregate_report(
    dataset_path: str,
    mode: str,
    top_k: int,
    rerank: bool,
    rerank_top_n: int,
    answer_provider: str,
    answer_model: str,
    case_results: list[EvaluationCaseResult],
) -> EvaluationBenchmarkReport:
    total = len(case_results)
    retrieval_hit_rate = _average([1.0 if item.retrieval_hit else 0.0 for item in case_results])
    citation_hit_rate = _average([1.0 if item.citation_hit else 0.0 for item in case_results])
    avg_latency = _average([float(item.latency_ms) for item in case_results])
    avg_faithfulness = _average([item.faithfulness_proxy for item in case_results])
    avg_citation_coverage = _average([item.citation_coverage for item in case_results])
    avg_completeness = _average([item.completeness_proxy for item in case_results])

    by_category: dict[str, list[EvaluationCaseResult]] = {}
    for item in case_results:
        by_category.setdefault(item.category, []).append(item)

    category_summaries: list[EvaluationCategorySummary] = []
    for category in sorted(by_category):
        subset = by_category[category]
        category_summaries.append(
            EvaluationCategorySummary(
                category=category,
                case_count=len(subset),
                retrieval_hit_rate=_average([1.0 if row.retrieval_hit else 0.0 for row in subset]),
                citation_hit_rate=_average([1.0 if row.citation_hit else 0.0 for row in subset]),
                avg_latency_ms=_average([float(row.latency_ms) for row in subset]),
                avg_faithfulness_proxy=_average([row.faithfulness_proxy for row in subset]),
                avg_citation_coverage=_average([row.citation_coverage for row in subset]),
                avg_completeness_proxy=_average([row.completeness_proxy for row in subset]),
            )
        )

    return EvaluationBenchmarkReport(
        dataset_path=dataset_path,
        generated_at=datetime.now(UTC),
        mode=mode,
        top_k=top_k,
        rerank=rerank,
        rerank_top_n=rerank_top_n,
        answer_provider=answer_provider,
        answer_model=answer_model,
        total_cases=total,
        retrieval_hit_rate=retrieval_hit_rate,
        citation_hit_rate=citation_hit_rate,
        avg_latency_ms=avg_latency,
        avg_faithfulness_proxy=avg_faithfulness,
        avg_citation_coverage=avg_citation_coverage,
        avg_completeness_proxy=avg_completeness,
        categories=category_summaries,
        cases=case_results,
    )


def _estimate_cost_usd(answer: str, answer_provider: str) -> float:
    if answer_provider != "openai":
        return 0.0
    token_count = len(tokenize(answer))
    return token_count * 0.000001


def _average(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
