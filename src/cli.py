from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated
from uuid import UUID

import typer

from src.core.config import get_settings
from src.core.logging import configure_logging
from src.db.session import session_scope
from src.ingestion.pipelines import ChunkingService, IngestionService

app = typer.Typer(help="SecRAG Lab CLI")


@app.command("status")
def status() -> None:
    """Show CLI status."""
    typer.echo("SecRAG CLI is installed.")


@app.command("ingest")
def ingest(
    input_path: Annotated[
        Path | None,
        typer.Option("--input-path", help="Root folder to ingest recursively."),
    ] = None,
    format_filter: Annotated[
        list[str] | None,
        typer.Option(
            "--format",
            "-f",
            help=(
                "Optional format filter (e.g. md, html, json, pdf). "
                "Repeat flag to include multiple."
            ),
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Parse and report without DB writes."),
    ] = False,
    log_format: Annotated[
        str,
        typer.Option("--log-format", help="Output format: json or plain."),
    ] = "json",
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable DEBUG logging."),
    ] = False,
) -> None:
    """Ingest documents into the normalized document store."""
    settings = get_settings()
    configure_logging(level="DEBUG" if verbose else settings.log_level)

    target_path = input_path or settings.raw_data_dir
    if not target_path.exists() or not target_path.is_dir():
        raise typer.BadParameter(f"Input path does not exist or is not a directory: {target_path}")

    allowed = {value.lower().lstrip(".") for value in format_filter} if format_filter else None

    if dry_run:
        service = IngestionService(session=None, min_text_length=settings.ingest_min_text_length)
        report = service.ingest_path(input_path=target_path, allowed_formats=allowed, dry_run=True)
    else:
        with session_scope() as session:
            service = IngestionService(
                session=session,
                min_text_length=settings.ingest_min_text_length,
            )
            report = service.ingest_path(
                input_path=target_path,
                allowed_formats=allowed,
                dry_run=False,
            )

    if log_format == "json":
        typer.echo(report.model_dump_json(indent=2))
        return

    typer.echo(
        "\n".join(
            [
                f"processed={report.processed}",
                f"succeeded={report.succeeded}",
                f"skipped={report.skipped}",
                f"failed={report.failed}",
                f"failures={len(report.failures)}",
            ]
        )
    )
    if report.failures:
        typer.echo(json.dumps([item.model_dump() for item in report.failures], indent=2))


@app.command("chunk-documents")
def chunk_documents(
    strategy: Annotated[
        str | None,
        typer.Option(
            "--strategy",
            help="Chunking strategy: fixed-token or section-aware.",
        ),
    ] = None,
    limit: Annotated[int, typer.Option("--limit", help="Max number of documents to chunk.")] = 100,
    source: Annotated[
        str | None, typer.Option("--source", help="Optional source path filter.")
    ] = None,
    chunk_size: Annotated[
        int | None, typer.Option("--chunk-size", help="Override chunk size.")
    ] = None,
    chunk_overlap: Annotated[
        int | None,
        typer.Option("--chunk-overlap", help="Override token overlap between chunks."),
    ] = None,
) -> None:
    """Create and persist retrieval chunks for ingested documents."""
    settings = get_settings()
    selected_strategy = strategy or settings.default_chunk_strategy

    with session_scope() as session:
        service = ChunkingService(
            session=session,
            chunk_size=chunk_size or settings.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        )
        report = service.chunk_documents(
            strategy=selected_strategy,
            limit=limit,
            source=source,
        )

    typer.echo(report.model_dump_json(indent=2))


@app.command("preview-chunks")
def preview_chunks(
    source: Annotated[str | None, typer.Option("--source", help="Document source path.")] = None,
    document_id: Annotated[
        UUID | None, typer.Option("--document-id", help="Document UUID.")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", help="Number of chunks to preview.")] = 5,
) -> None:
    """Display persisted chunk previews for one document."""
    if source is None and document_id is None:
        raise typer.BadParameter("Provide --source or --document-id.")

    settings = get_settings()
    with session_scope() as session:
        service = ChunkingService(
            session=session,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        previews = service.preview_chunks(limit=limit, source=source, document_id=document_id)

    payload = [preview.model_dump() for preview in previews]
    typer.echo(json.dumps(payload, indent=2))


def run() -> None:
    app()


if __name__ == "__main__":
    run()
