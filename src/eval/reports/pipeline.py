from __future__ import annotations

import json
from pathlib import Path

from src.eval.benchmarks import EvaluationBenchmarkReport


def write_benchmark_json(report: EvaluationBenchmarkReport, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def write_benchmark_markdown(report: EvaluationBenchmarkReport, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# Advanced RAG Benchmark Report")
    lines.append("")
    lines.append(f"- generated_at: `{report.generated_at.isoformat()}`")
    lines.append(f"- dataset_path: `{report.dataset_path}`")
    lines.append(f"- mode: `{report.mode}`")
    lines.append(f"- top_k: `{report.top_k}`")
    lines.append(f"- rerank: `{report.rerank}`")
    lines.append(f"- rerank_top_n: `{report.rerank_top_n}`")
    lines.append(f"- answer_provider: `{report.answer_provider}`")
    lines.append(f"- answer_model: `{report.answer_model}`")
    lines.append("")
    lines.append("## Overall Metrics")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---:|")
    lines.append(f"| total_cases | {report.total_cases} |")
    lines.append(f"| retrieval_hit_rate | {report.retrieval_hit_rate:.3f} |")
    lines.append(f"| citation_hit_rate | {report.citation_hit_rate:.3f} |")
    lines.append(f"| avg_latency_ms | {report.avg_latency_ms:.1f} |")
    lines.append(f"| avg_faithfulness_proxy | {report.avg_faithfulness_proxy:.3f} |")
    lines.append(f"| avg_citation_coverage | {report.avg_citation_coverage:.3f} |")
    lines.append(f"| avg_completeness_proxy | {report.avg_completeness_proxy:.3f} |")
    lines.append("")
    lines.append("## Category Breakdown")
    lines.append("")
    lines.append(
        "| category | cases | retrieval_hit_rate | citation_hit_rate | avg_latency_ms | "
        "avg_faithfulness_proxy | avg_citation_coverage | avg_completeness_proxy |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in report.categories:
        lines.append(
            f"| {item.category} | {item.case_count} | {item.retrieval_hit_rate:.3f} | "
            f"{item.citation_hit_rate:.3f} | {item.avg_latency_ms:.1f} | "
            f"{item.avg_faithfulness_proxy:.3f} | {item.avg_citation_coverage:.3f} | "
            f"{item.avg_completeness_proxy:.3f} |"
        )
    lines.append("")
    lines.append("## Case Results")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps([item.model_dump() for item in report.cases], indent=2))
    lines.append("```")
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
