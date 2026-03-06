from __future__ import annotations

from pathlib import Path

from src.ingestion.pipelines.ingest import IngestionService


def test_ingest_dry_run_counts_supported_and_unsupported(tmp_path: Path) -> None:
    (tmp_path / "good.md").write_text("# Title\n\nThis is sufficient content.", encoding="utf-8")
    (tmp_path / "good.json").write_text(
        '{"title": "A", "text": "Enough text to pass."}', encoding="utf-8"
    )
    (tmp_path / "skip.txt").write_text("plain text", encoding="utf-8")

    service = IngestionService(session=None, min_text_length=10)
    report = service.ingest_path(input_path=tmp_path, dry_run=True)

    assert report.processed == 3
    assert report.succeeded == 2
    assert report.skipped == 1
    assert report.failed == 0
    assert any(item.reason_code == "unsupported_format" for item in report.failures)


def test_ingest_marks_weak_text_as_skipped(tmp_path: Path) -> None:
    (tmp_path / "tiny.md").write_text("# Tiny\n\nshort", encoding="utf-8")

    service = IngestionService(session=None, min_text_length=100)
    report = service.ingest_path(input_path=tmp_path, dry_run=True)

    assert report.processed == 1
    assert report.succeeded == 0
    assert report.skipped == 1
    assert any(item.reason_code == "weak_text" for item in report.failures)


def test_ingest_respects_format_filter(tmp_path: Path) -> None:
    (tmp_path / "nist.md").write_text("# NIST\n\npolicy text", encoding="utf-8")
    (tmp_path / "cwe.json").write_text('{"title": "CWE", "text": "json text"}', encoding="utf-8")

    service = IngestionService(session=None, min_text_length=3)
    report = service.ingest_path(
        input_path=tmp_path,
        allowed_formats={"md"},
        dry_run=True,
    )

    assert report.processed == 2
    assert report.succeeded == 1
    assert report.skipped == 1
    assert any(item.reason_code == "filtered_out" for item in report.failures)
