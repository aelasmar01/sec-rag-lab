from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from src.core.config import get_settings
from src.rag.advanced import build_advanced_rag_pipeline
from src.retrieval.vector import build_embedder

from apps.api.deps import get_db_session
from apps.api.schemas import QueryRequest, QueryResponse

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
def run_query(
    payload: QueryRequest,
    session: Annotated[Session, Depends(get_db_session)],
) -> QueryResponse:
    settings = get_settings()

    selected_provider = payload.embedding_provider or settings.embedding_provider
    selected_model = payload.embedding_model or settings.openai_embed_model
    selected_dimensions = payload.embedding_dimensions or settings.embedding_dimensions
    if payload.answer_model:
        answer_model = payload.answer_model
    elif payload.answer_generator_provider == "template":
        answer_model = "extractive-template-v1"
    else:
        answer_model = settings.openai_chat_model

    if selected_dimensions != settings.embedding_dimensions:
        raise HTTPException(
            status_code=400,
            detail=(
                "Embedding dimension must match schema dimension "
                f"({settings.embedding_dimensions})."
            ),
        )

    try:
        embedder = build_embedder(
            provider=selected_provider,
            api_key=settings.openai_api_key,
            model_name=selected_model,
            dimensions=selected_dimensions,
        )
        pipeline = build_advanced_rag_pipeline(
            session=session,
            embedder=embedder,
            answer_generator_provider=payload.answer_generator_provider,
            answer_model_name=answer_model,
            openai_api_key=settings.openai_api_key,
        )
        report = pipeline.run(
            query=payload.query,
            mode=payload.mode,
            top_k=payload.top_k,
            source=payload.source,
            rerank=payload.rerank,
            rerank_top_n=payload.rerank_top_n,
            persist_run=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return QueryResponse.model_validate(report.model_dump())
