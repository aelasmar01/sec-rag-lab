from __future__ import annotations

import pytest
from src.retrieval.vector import HashEmbedder, build_embedder


def test_hash_embedder_returns_stable_dimensions() -> None:
    embedder = HashEmbedder(dimensions=64)

    first = embedder.embed_query("privileged access review")
    second = embedder.embed_query("privileged access review")

    assert len(first) == 64
    assert first == second


def test_hash_embedder_changes_when_text_changes() -> None:
    embedder = HashEmbedder(dimensions=64)

    first = embedder.embed_query("xss mitigation guidance")
    second = embedder.embed_query("privileged access review")

    assert first != second


def test_build_openai_embedder_requires_api_key() -> None:
    with pytest.raises(ValueError):
        build_embedder(
            provider="openai",
            api_key="",
            model_name="text-embedding-3-large",
            dimensions=3072,
        )
