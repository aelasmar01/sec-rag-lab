from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    provider: str
    model_name: str
    dimensions: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


class Reranker(Protocol):
    provider: str
    model_name: str

    def score(self, query: str, passages: list[str]) -> list[float]:
        ...
