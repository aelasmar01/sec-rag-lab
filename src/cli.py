from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from src.core.config import get_settings
from src.core.logging import configure_logging
from src.db.session import session_scope
from src.ingestion.pipelines import IngestionService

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
                session=session, min_text_length=settings.ingest_min_text_length
            )
            report = service.ingest_path(
                input_path=target_path, allowed_formats=allowed, dry_run=False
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


def run() -> None:
    app()


if __name__ == "__main__":
    run()
