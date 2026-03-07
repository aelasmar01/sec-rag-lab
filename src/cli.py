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
from src.retrieval.hybrid import RetrievalBenchmarkRunner, RetrievalModeRunner
from src.retrieval.interfaces import Embedder
from src.retrieval.keyword import KeywordRetriever
from src.retrieval.vector import VectorEmbeddingService, VectorRetriever, build_embedder

app = typer.Typer(help="SecRAG Lab CLI")


def _build_embedder_from_flags(
    provider: str | None,
    model: str | None,
    dimensions: int | None,
) -> Embedder:
    settings = get_settings()
    selected_provider = provider or settings.embedding_provider
    selected_model = model or settings.openai_embed_model
    selected_dimensions = dimensions or settings.embedding_dimensions

    if selected_dimensions != settings.embedding_dimensions:
        raise typer.BadParameter(
            "Embedding dimension must match schema dimension "
            f"({settings.embedding_dimensions})."
        )

    return build_embedder(
        provider=selected_provider,
        api_key=settings.openai_api_key,
        model_name=selected_model,
        dimensions=selected_dimensions,
    )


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


@app.command("embed-chunks")
def embed_chunks(
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Embedding provider: openai or hash."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Embedding model name."),
    ] = None,
    limit: Annotated[int, typer.Option("--limit", help="Max chunks to embed.")] = 500,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Embedding batch size.")] = 32,
    source: Annotated[
        str | None, typer.Option("--source", help="Optional document source filter.")
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-embed chunks even if embedding rows already exist."),
    ] = False,
    dimensions: Annotated[
        int | None,
        typer.Option("--dimensions", help="Embedding vector dimensions."),
    ] = None,
) -> None:
    """Generate and persist vector embeddings for chunk records."""
    embedder = _build_embedder_from_flags(
        provider=provider,
        model=model,
        dimensions=dimensions,
    )

    with session_scope() as session:
        service = VectorEmbeddingService(session=session, embedder=embedder)
        report = service.embed_chunks(
            limit=limit,
            batch_size=batch_size,
            source=source,
            force=force,
        )

    typer.echo(report.model_dump_json(indent=2))


@app.command("vector-retrieve")
def vector_retrieve(
    query: Annotated[str, typer.Option("--query", help="Query text to embed and search.")],
    top_k: Annotated[int, typer.Option("--top-k", help="Top results to return.")] = 5,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Embedding provider used for query embedding."),
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="Embedding model name.")] = None,
    source: Annotated[str | None, typer.Option("--source", help="Optional source filter.")] = None,
    dimensions: Annotated[
        int | None,
        typer.Option("--dimensions", help="Embedding dimensions for query vector."),
    ] = None,
) -> None:
    """Run vector similarity search and return scored chunk matches."""
    embedder = _build_embedder_from_flags(
        provider=provider,
        model=model,
        dimensions=dimensions,
    )

    with session_scope() as session:
        retriever = VectorRetriever(session=session, embedder=embedder)
        report = retriever.retrieve(query=query, top_k=top_k, source=source)

    typer.echo(report.model_dump_json(indent=2))


@app.command("retrieve")
def retrieve(
    query: Annotated[str, typer.Option("--query", help="Query text to search.")],
    mode: Annotated[
        str,
        typer.Option("--mode", help="Retrieval mode: vector, keyword, or hybrid."),
    ] = "hybrid",
    top_k: Annotated[int, typer.Option("--top-k", help="Top results to return.")] = 5,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Embedding provider for vector or hybrid modes."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Embedding model for vector or hybrid modes."),
    ] = None,
    dimensions: Annotated[
        int | None,
        typer.Option("--dimensions", help="Embedding dimensions for vector or hybrid modes."),
    ] = None,
    source: Annotated[str | None, typer.Option("--source", help="Optional source filter.")] = None,
) -> None:
    """Run retrieval with explicit mode selection."""
    normalized_mode = mode.lower().strip()

    with session_scope() as session:
        keyword_retriever = KeywordRetriever(session=session)
        if normalized_mode == "keyword":
            report = keyword_retriever.retrieve(query=query, top_k=top_k, source=source)
        else:
            embedder = _build_embedder_from_flags(
                provider=provider,
                model=model,
                dimensions=dimensions,
            )
            vector_retriever = VectorRetriever(session=session, embedder=embedder)
            mode_runner = RetrievalModeRunner(
                vector_retriever=vector_retriever,
                keyword_retriever=keyword_retriever,
            )
            try:
                report = mode_runner.retrieve(
                    mode=normalized_mode,
                    query=query,
                    top_k=top_k,
                    source=source,
                )
            except ValueError as exc:
                raise typer.BadParameter(str(exc)) from exc

    typer.echo(report.model_dump_json(indent=2))


@app.command("benchmark-retrieval")
def benchmark_retrieval(
    dataset: Annotated[
        Path,
        typer.Option(
            "--dataset",
            help="JSON dataset of retrieval benchmark cases.",
        ),
    ] = Path("data/benchmark/retrieval_compare_cases.json"),
    top_k: Annotated[int, typer.Option("--top-k", help="Recall@k cutoff.")] = 1,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Embedding provider for vector and hybrid runs."),
    ] = "hash",
    model: Annotated[
        str | None,
        typer.Option("--model", help="Embedding model for vector and hybrid runs."),
    ] = None,
    dimensions: Annotated[
        int | None,
        typer.Option("--dimensions", help="Embedding dimensions for vector and hybrid runs."),
    ] = None,
    source: Annotated[
        str | None,
        typer.Option("--source", help="Optional source filter across benchmark queries."),
    ] = None,
    auto_embed: Annotated[
        bool,
        typer.Option("--auto-embed/--no-auto-embed", help="Generate missing embeddings first."),
    ] = True,
) -> None:
    """Compare vector-only vs hybrid retrieval over a benchmark dataset."""
    if not dataset.exists():
        raise typer.BadParameter(f"Dataset does not exist: {dataset}")

    embedder = _build_embedder_from_flags(
        provider=provider,
        model=model,
        dimensions=dimensions,
    )

    with session_scope() as session:
        if auto_embed:
            embed_service = VectorEmbeddingService(session=session, embedder=embedder)
            embed_service.embed_chunks(
                limit=5000,
                batch_size=64,
                source=source,
                force=False,
            )

        vector_retriever = VectorRetriever(session=session, embedder=embedder)
        keyword_retriever = KeywordRetriever(session=session)
        runner = RetrievalBenchmarkRunner(
            vector_retriever=vector_retriever,
            keyword_retriever=keyword_retriever,
        )
        cases = runner.load_cases(dataset_path=dataset)
        report = runner.run(cases=cases, top_k=top_k, source=source)

    typer.echo(report.model_dump_json(indent=2))


def run() -> None:
    app()


if __name__ == "__main__":
    run()
