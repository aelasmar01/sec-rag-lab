from __future__ import annotations

import hashlib
import math
import re

from openai import OpenAI

from src.retrieval.interfaces import Embedder

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


class OpenAIEmbedder:
    provider = "openai"

    def __init__(self, api_key: str, model_name: str, dimensions: int):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for provider=openai")

        self.model_name = model_name
        self.dimensions = dimensions
        self._client = OpenAI(api_key=api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        if self.dimensions > 0:
            response = self._client.embeddings.create(
                model=self.model_name,
                input=texts,
                dimensions=self.dimensions,
            )
        else:
            response = self._client.embeddings.create(
                model=self.model_name,
                input=texts,
            )
        vectors = [list(item.embedding) for item in response.data]

        for vector in vectors:
            if len(vector) != self.dimensions:
                raise ValueError(
                    f"Embedding dimension mismatch. expected={self.dimensions} actual={len(vector)}"
                )
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class HashEmbedder:
    provider = "hash"

    def __init__(self, dimensions: int):
        if dimensions <= 0:
            raise ValueError("dimensions must be > 0")

        self.model_name = "hash-bow-v1"
        self.dimensions = dimensions

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_single(query)

    def _embed_single(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = [token.lower() for token in _TOKEN_PATTERN.findall(text)]

        if not tokens:
            return vector

        for token in tokens:
            token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
            index = int(token_hash[:8], 16) % self.dimensions
            sign = 1.0 if int(token_hash[8:10], 16) % 2 == 0 else -1.0
            weight = 1.0 + (int(token_hash[10:12], 16) / 255.0)
            vector[index] += sign * weight

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


def build_embedder(provider: str, api_key: str, model_name: str, dimensions: int) -> Embedder:
    normalized = provider.lower().strip()
    if normalized == "openai":
        return OpenAIEmbedder(api_key=api_key, model_name=model_name, dimensions=dimensions)
    if normalized == "hash":
        return HashEmbedder(dimensions=dimensions)
    raise ValueError(f"Unsupported embedding provider: {provider}")
