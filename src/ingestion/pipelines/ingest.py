from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from src.core.logging import get_logger
from src.core.models import IngestionFailure, IngestionReport, NormalizedDocument
from src.db.repos import DocumentRepository
from src.ingestion.loaders import DocumentLoadError, LoadedDocument, get_loader_for_path
from src.ingestion.metadata import build_document_metadata


class IngestionService:
    def __init__(
        self,
        session: Session | None,
        min_text_length: int,
    ):
        self._session = session
        self._min_text_length = min_text_length
        self._logger = get_logger(__name__)

    def ingest_path(
        self,
        input_path: Path,
        allowed_formats: set[str] | None = None,
        dry_run: bool = False,
    ) -> IngestionReport:
        report = IngestionReport()
        files = sorted(path for path in input_path.rglob("*") if path.is_file())

        repository = (
            DocumentRepository(self._session) if self._session is not None and not dry_run else None
        )

        normalized_formats: set[str] | None = None
        if allowed_formats:
            normalized_formats = {self._normalize_format(value) for value in allowed_formats}

        for file_path in files:
            report.processed += 1

            suffix = self._normalize_format(file_path.suffix)
            if normalized_formats and suffix not in normalized_formats:
                report.skipped += 1
                self._record_failure(
                    report,
                    source=str(file_path),
                    reason_code="filtered_out",
                    detail=f"Format '{suffix}' not requested",
                    skip_only=True,
                )
                continue

            loader = get_loader_for_path(file_path)
            if loader is None:
                report.skipped += 1
                self._record_failure(
                    report,
                    source=str(file_path),
                    reason_code="unsupported_format",
                    detail="No loader registered for this extension",
                    skip_only=True,
                )
                continue

            try:
                loaded = loader.load(file_path)
                normalized = self._normalize_loaded_document(loaded)
                checksum = self._checksum(normalized.raw_text)
                text_is_weak = len(normalized.raw_text.strip()) < self._min_text_length

                status = "weak_text" if text_is_weak else "ingested"
                if repository is not None:
                    repository.upsert_document(payload=normalized, checksum=checksum, status=status)

                if text_is_weak:
                    report.skipped += 1
                    self._record_failure(
                        report,
                        source=str(file_path),
                        reason_code="weak_text",
                        detail=(
                            f"Extracted text too short (< {self._min_text_length} chars). "
                            "Document persisted with weak_text status."
                        ),
                        skip_only=True,
                    )
                else:
                    report.succeeded += 1
                    self._logger.info(
                        "ingest_success",
                        extra={
                            "extra_fields": {
                                "source": str(file_path),
                                "doc_type": normalized.doc_type,
                                "status": status,
                            }
                        },
                    )

            except DocumentLoadError as exc:
                report.failed += 1
                self._record_failure(
                    report,
                    source=str(file_path),
                    reason_code="load_error",
                    detail=str(exc),
                    skip_only=False,
                )
            except Exception as exc:  # pragma: no cover - safety fallback
                report.failed += 1
                self._record_failure(
                    report,
                    source=str(file_path),
                    reason_code="persistence_error",
                    detail=str(exc),
                    skip_only=False,
                )

        return report

    def _normalize_loaded_document(self, loaded: LoadedDocument) -> NormalizedDocument:
        metadata = build_document_metadata(loaded)

        return NormalizedDocument(
            source=str(loaded.source_path),
            doc_type=loaded.doc_type,
            title=loaded.title,
            raw_text=loaded.text,
            metadata=metadata,
            ingested_at=datetime.now(UTC),
        )

    @staticmethod
    def _normalize_format(value: str) -> str:
        return value.lower().lstrip(".").strip()

    @staticmethod
    def _checksum(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _record_failure(
        self,
        report: IngestionReport,
        source: str,
        reason_code: str,
        detail: str,
        skip_only: bool,
    ) -> None:
        report.failures.append(
            IngestionFailure(source=source, reason_code=reason_code, detail=detail)
        )

        level = "warning" if skip_only else "error"
        log_payload = {
            "source": source,
            "reason_code": reason_code,
            "detail": detail,
        }

        if level == "warning":
            self._logger.warning("ingest_skip", extra={"extra_fields": log_payload})
        else:
            self._logger.error("ingest_failure", extra={"extra_fields": log_payload})
