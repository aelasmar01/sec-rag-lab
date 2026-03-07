from __future__ import annotations

import pandas as pd  # type: ignore[import-untyped]
import streamlit as st
from src.core.config import get_settings
from src.db.session import session_scope
from src.rag.advanced import build_advanced_rag_pipeline
from src.retrieval.vector import build_embedder

st.set_page_config(page_title="SecRAG Lab", layout="wide")

settings = get_settings()

st.title("SecRAG Lab")
st.caption("Advanced RAG baseline: retrieve -> rerank -> generate -> persist")

left, right = st.columns([2, 1])

with left:
    query = st.text_area(
        "Security question",
        value="What does NIST recommend for privileged access review frequency?",
        height=120,
    )
    mode = st.selectbox("Retrieval mode", options=["hybrid", "vector", "keyword"], index=0)
    top_k = st.slider("Top-k chunks", min_value=1, max_value=15, value=5)

with right:
    embedding_provider = st.selectbox("Embedding provider", options=["hash", "openai"], index=0)
    rerank_enabled = st.checkbox("Enable reranking", value=True)
    rerank_top_n = st.slider("Rerank top-n", min_value=1, max_value=20, value=10)
    answer_provider = st.selectbox("Answer provider", options=["template", "openai"], index=0)

run_clicked = st.button("Run Query")

if run_clicked:
    if not query.strip():
        st.error("Please enter a query.")
    else:
        try:
            embedder = build_embedder(
                provider=embedding_provider,
                api_key=settings.openai_api_key,
                model_name=settings.openai_embed_model,
                dimensions=settings.embedding_dimensions,
            )
            with session_scope() as session:
                pipeline = build_advanced_rag_pipeline(
                    session=session,
                    embedder=embedder,
                    answer_generator_provider=answer_provider,
                    answer_model_name=settings.openai_chat_model,
                    openai_api_key=settings.openai_api_key,
                )
                report = pipeline.run(
                    query=query,
                    mode=mode,
                    top_k=top_k,
                    rerank=rerank_enabled,
                    rerank_top_n=rerank_top_n,
                    persist_run=True,
                )

            st.success("Query completed.")
            st.markdown("### Answer")
            st.write(report.answer)

            st.markdown("### Run metadata")
            st.json(
                {
                    "query_run_id": str(report.query_run_id) if report.query_run_id else None,
                    "latency_ms": report.latency_ms,
                    "generator_provider": report.generator_provider,
                    "generator_model": report.generator_model,
                    "mode": report.mode,
                    "top_k": report.top_k,
                    "rerank_applied": bool(report.rerank and report.rerank.applied),
                }
            )

            st.markdown("### Citations")
            citation_rows = [
                {
                    "citation_id": item.citation_id,
                    "source": item.source,
                    "title": item.title,
                    "rank": item.rank,
                    "score": round(item.score, 4),
                    "preview": item.content_preview,
                }
                for item in report.citations
            ]
            if citation_rows:
                st.dataframe(pd.DataFrame(citation_rows), use_container_width=True)
            else:
                st.info("No citations were returned for this query.")

            st.markdown("### Retrieval trace")
            trace_rows = [
                {
                    "rank": hit.rank,
                    "source": hit.source,
                    "title": hit.title,
                    "retriever": hit.retriever,
                    "score": round(hit.score, 4),
                    "pre_rerank_rank": hit.pre_rerank_rank,
                    "post_rerank_rank": hit.post_rerank_rank,
                    "preview": hit.content_preview,
                }
                for hit in report.retrieval_results
            ]
            st.dataframe(pd.DataFrame(trace_rows), use_container_width=True)
        except Exception as exc:  # pragma: no cover - UI error path
            st.error(f"Query failed: {exc}")
