from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

from src.core.models import (
    RetrievalBenchmarkCase,
    RetrievalBenchmarkCaseResult,
    RetrievalBenchmarkReport,
    RetrievalHit,
    RetrievalReport,
    VectorRetrievalReport,
)
from src.retrieval.keyword import KeywordRetriever
from src.retrieval.vector import VectorRetriever


class _FusionRow(TypedDict):
    hit: RetrievalHit
    rrf_score: float
    sources: list[str]


def _hit_expected_source(hits: list[RetrievalHit], expected_source_substring: str) -> bool:
    expected = expected_source_substring.lower()
    return any(expected in hit.source.lower() for hit in hits)


class HybridRetriever:
    def __init__(
        self,
        vector_retriever: VectorRetriever,
        keyword_retriever: KeywordRetriever,
    ):
        self._vector = vector_retriever
        self._keyword = keyword_retriever

    def retrieve(
        self,
        query: str,
        top_k: int,
        source: str | None = None,
        vector_k: int | None = None,
        keyword_k: int | None = None,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        keyword_weight: float = 1.15,
    ) -> RetrievalReport:
        vector_limit = vector_k or max(top_k * 3, top_k)
        keyword_limit = keyword_k or max(top_k * 3, top_k)

        vector_hits = _to_generic_hits(
            self._vector.retrieve(query=query, top_k=vector_limit, source=source)
        )
        keyword_hits = self._keyword.retrieve(
            query=query,
            top_k=keyword_limit,
            source=source,
        ).results

        by_chunk: dict[str, _FusionRow] = {}

        for hits, label in ((vector_hits, "vector"), (keyword_hits, "keyword")):
            weight = keyword_weight if label == "keyword" else vector_weight
            for rank, hit in enumerate(hits, start=1):
                key = str(hit.chunk_id)
                if key not in by_chunk:
                    by_chunk[key] = {
                        "hit": hit,
                        "rrf_score": 0.0,
                        "sources": [],
                    }
                by_chunk[key]["rrf_score"] = by_chunk[key]["rrf_score"] + (
                    weight / (rrf_k + rank)
                )
                source_list = by_chunk[key]["sources"]
                if label not in source_list:
                    source_list.append(label)

        ranked = sorted(
            by_chunk.values(),
            key=lambda row: row["rrf_score"],
            reverse=True,
        )[:top_k]

        results: list[RetrievalHit] = []
        for rank, row in enumerate(ranked, start=1):
            hit = row["hit"]
            score = row["rrf_score"]
            sources = row["sources"]
            merged_metadata = dict(hit.metadata)
            merged_metadata["fusion"] = {
                "method": "rrf",
                "sources": sources,
            }
            results.append(
                RetrievalHit(
                    chunk_id=hit.chunk_id,
                    document_id=hit.document_id,
                    source=hit.source,
                    title=hit.title,
                    score=score,
                    rank=rank,
                    retriever="hybrid",
                    content_preview=hit.content_preview,
                    metadata=merged_metadata,
                )
            )

        return RetrievalReport(query=query, mode="hybrid", top_k=top_k, results=results)


class RetrievalModeRunner:
    def __init__(
        self,
        vector_retriever: VectorRetriever,
        keyword_retriever: KeywordRetriever,
    ):
        self._vector = vector_retriever
        self._keyword = keyword_retriever
        self._hybrid = HybridRetriever(
            vector_retriever=vector_retriever,
            keyword_retriever=keyword_retriever,
        )

    def retrieve(
        self,
        mode: str,
        query: str,
        top_k: int,
        source: str | None = None,
    ) -> RetrievalReport:
        normalized = mode.lower().strip()

        if normalized == "vector":
            vector_report = self._vector.retrieve(query=query, top_k=top_k, source=source)
            return RetrievalReport(
                query=query,
                mode="vector",
                top_k=top_k,
                results=_to_generic_hits(vector_report),
            )
        if normalized == "keyword":
            return self._keyword.retrieve(query=query, top_k=top_k, source=source)
        if normalized == "hybrid":
            return self._hybrid.retrieve(query=query, top_k=top_k, source=source)

        raise ValueError(f"Unsupported retrieval mode: {mode}")


class RetrievalBenchmarkRunner:
    def __init__(
        self,
        vector_retriever: VectorRetriever,
        keyword_retriever: KeywordRetriever,
    ):
        self._vector = vector_retriever
        self._hybrid = HybridRetriever(
            vector_retriever=vector_retriever,
            keyword_retriever=keyword_retriever,
        )

    @staticmethod
    def load_cases(dataset_path: Path) -> list[RetrievalBenchmarkCase]:
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("Benchmark dataset must be a JSON list of cases.")
        return [RetrievalBenchmarkCase.model_validate(item) for item in payload]

    def run(
        self,
        cases: list[RetrievalBenchmarkCase],
        top_k: int,
        source: str | None = None,
    ) -> RetrievalBenchmarkReport:
        case_results: list[RetrievalBenchmarkCaseResult] = []
        vector_hits = 0
        hybrid_hits = 0
        improved_cases: list[str] = []

        for case in cases:
            vector_report = self._vector.retrieve(query=case.query, top_k=top_k, source=source)
            vector_generic = _to_generic_hits(vector_report)
            hybrid_report = self._hybrid.retrieve(query=case.query, top_k=top_k, source=source)

            vector_match = _hit_expected_source(vector_generic, case.expected_source_substring)
            hybrid_match = _hit_expected_source(
                hybrid_report.results,
                case.expected_source_substring,
            )

            if vector_match:
                vector_hits += 1
            if hybrid_match:
                hybrid_hits += 1
            if hybrid_match and not vector_match:
                improved_cases.append(case.case_id)

            case_results.append(
                RetrievalBenchmarkCaseResult(
                    case_id=case.case_id,
                    query=case.query,
                    expected_source_substring=case.expected_source_substring,
                    vector_hit=vector_match,
                    hybrid_hit=hybrid_match,
                    vector_top_sources=[hit.source for hit in vector_generic],
                    hybrid_top_sources=[hit.source for hit in hybrid_report.results],
                )
            )

        total = len(cases)
        vector_recall = (vector_hits / total) if total else 0.0
        hybrid_recall = (hybrid_hits / total) if total else 0.0

        return RetrievalBenchmarkReport(
            top_k=top_k,
            total_cases=total,
            vector_hits=vector_hits,
            hybrid_hits=hybrid_hits,
            vector_recall_at_k=vector_recall,
            hybrid_recall_at_k=hybrid_recall,
            hybrid_improved_cases=improved_cases,
            cases=case_results,
        )


def _to_generic_hits(vector_report: VectorRetrievalReport) -> list[RetrievalHit]:
    generic_hits: list[RetrievalHit] = []
    for rank, hit in enumerate(vector_report.results, start=1):
        generic_hits.append(
            RetrievalHit(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                source=hit.source,
                title=hit.title,
                score=hit.score,
                rank=rank,
                retriever="vector",
                content_preview=hit.content_preview,
                metadata=hit.metadata,
            )
        )
    return generic_hits
