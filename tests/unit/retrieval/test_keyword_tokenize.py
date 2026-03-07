from src.retrieval.keyword import tokenize


def test_tokenize_normalizes_to_lowercase_tokens() -> None:
    tokens = tokenize("OWASP XSS: Output-Encoding v2")

    assert tokens == ["owasp", "xss", "output", "encoding", "v2"]
