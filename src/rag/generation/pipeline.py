from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI


class AnswerGenerator(Protocol):
    provider: str
    model_name: str

    def generate(self, query: str, contexts: list[str]) -> str:
        ...


@dataclass
class TemplateAnswerGenerator:
    provider: str = "template"
    model_name: str = "extractive-template-v1"

    def generate(self, query: str, contexts: list[str]) -> str:
        if not contexts:
            return (
                "I could not find enough relevant evidence in the indexed corpus "
                "to answer this question confidently."
            )

        lines = ["Based on the retrieved evidence:"]
        for index, context in enumerate(contexts, start=1):
            snippet = _summarize_text(context)
            lines.append(f"- {snippet} [C{index}]")
        lines.append(
            f"\nAnswer focus: {query.strip()}. "
            "Review the cited evidence for exact implementation details."
        )
        return "\n".join(lines)


class OpenAIChatAnswerGenerator:
    provider = "openai"

    def __init__(self, api_key: str, model_name: str):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for provider=openai answer generation.")
        self.model_name = model_name
        self._client = OpenAI(api_key=api_key)

    def generate(self, query: str, contexts: list[str]) -> str:
        if not contexts:
            return (
                "I could not find enough relevant evidence in the indexed corpus "
                "to answer this question confidently."
            )

        system_prompt = (
            "You answer security questions using only provided evidence. "
            "Cite evidence inline using tags like [C1], [C2]. "
            "If evidence is insufficient, say so briefly."
        )
        context_block = "\n\n".join(
            f"[C{index}] {item}" for index, item in enumerate(contexts, start=1)
        )
        user_prompt = (
            f"Question:\n{query}\n\n"
            f"Evidence:\n{context_block}\n\n"
            "Write a concise answer with citations."
        )

        response = self._client.chat.completions.create(
            model=self.model_name,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        return (content or "").strip()


def build_answer_generator(
    provider: str,
    model_name: str,
    api_key: str,
) -> AnswerGenerator:
    normalized = provider.strip().lower()
    if normalized == "template":
        return TemplateAnswerGenerator(model_name=model_name or "extractive-template-v1")
    if normalized == "openai":
        return OpenAIChatAnswerGenerator(api_key=api_key, model_name=model_name)
    raise ValueError(f"Unsupported answer generator provider: {provider}")


def ensure_citation_markers(answer: str, citation_count: int) -> str:
    if citation_count <= 0:
        return answer

    tags = [f"[C{index}]" for index in range(1, citation_count + 1)]
    if all(tag in answer for tag in tags):
        return answer

    suffix = " ".join(tags)
    base = answer.rstrip()
    if not base:
        return suffix
    return f"{base}\n\nCitations: {suffix}"


def _summarize_text(text: str, max_length: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_length:
        return cleaned
    return f"{cleaned[: max_length - 3].rstrip()}..."
