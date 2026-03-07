from src.rag.generation import TemplateAnswerGenerator, ensure_citation_markers


def test_template_generator_outputs_cited_bullets() -> None:
    generator = TemplateAnswerGenerator()
    answer = generator.generate(
        query="What does NIST recommend for access review cadence?",
        contexts=[
            (
                "title=NIST guidance source=data/raw/nist_access_review.md "
                "excerpt=quarterly review baseline"
            ),
            (
                "title=NIST evidence source=data/raw/nist_access_review.md "
                "excerpt=collect account owner and remediation details"
            ),
        ],
    )

    assert "Based on the retrieved evidence:" in answer
    assert "[C1]" in answer
    assert "[C2]" in answer


def test_ensure_citation_markers_appends_missing_tags() -> None:
    updated = ensure_citation_markers(
        answer="Short answer without explicit citations.",
        citation_count=2,
    )
    assert "[C1]" in updated
    assert "[C2]" in updated
