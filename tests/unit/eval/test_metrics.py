from src.eval.scorers import lexical_overlap_ratio, term_coverage_ratio, tokenize


def test_tokenize_normalizes_case() -> None:
    assert tokenize("CWE-79 Output Encoding") == ["cwe", "79", "output", "encoding"]


def test_lexical_overlap_ratio_scores_shared_tokens() -> None:
    score = lexical_overlap_ratio(
        answer="Use output encoding and input validation.",
        evidence_text="OWASP guidance recommends output encoding.",
    )
    assert 0.0 < score <= 1.0


def test_term_coverage_ratio_uses_required_terms() -> None:
    score = term_coverage_ratio(
        answer="Quarterly review should include account owner and remediation tracking.",
        required_terms=["quarterly", "account owner", "remediation"],
    )
    assert score == 1.0
