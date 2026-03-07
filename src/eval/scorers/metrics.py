from __future__ import annotations

import re

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_PATTERN.findall(text)]


def lexical_overlap_ratio(answer: str, evidence_text: str) -> float:
    answer_tokens = set(tokenize(answer))
    evidence_tokens = set(tokenize(evidence_text))
    if not answer_tokens or not evidence_tokens:
        return 0.0
    overlap = answer_tokens.intersection(evidence_tokens)
    return len(overlap) / len(answer_tokens)


def term_coverage_ratio(answer: str, required_terms: list[str]) -> float:
    if not required_terms:
        return 1.0
    normalized_answer = answer.lower()
    hits = 0
    for term in required_terms:
        if term.lower() in normalized_answer:
            hits += 1
    return hits / len(required_terms)
