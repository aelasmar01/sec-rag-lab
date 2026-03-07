from src.db.repos import normalize_source_path, source_path_variants


def test_normalize_source_path_to_posix() -> None:
    value = r"data\\raw\\nist_access_review.md"
    assert normalize_source_path(value) == "data/raw/nist_access_review.md"


def test_source_path_variants_include_windows_and_posix() -> None:
    variants = source_path_variants("data/raw/nist_access_review.md")
    assert "data/raw/nist_access_review.md" in variants
    assert r"data\raw\nist_access_review.md" in variants
