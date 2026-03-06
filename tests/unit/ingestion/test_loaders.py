from __future__ import annotations

from pathlib import Path

import pytest
from src.ingestion.loaders import DocumentLoadError
from src.ingestion.loaders.html_loader import HtmlLoader
from src.ingestion.loaders.json_loader import JsonLoader
from src.ingestion.loaders.markdown_loader import MarkdownLoader
from src.ingestion.loaders.pdf_loader import PdfLoader


@pytest.fixture
def tmp_dir(tmp_path: Path) -> Path:
    return tmp_path


def test_markdown_loader_extracts_title(tmp_dir: Path) -> None:
    file_path = tmp_dir / "nist.md"
    file_path.write_text("# NIST Sample\n\nbody", encoding="utf-8")

    doc = MarkdownLoader().load(file_path)

    assert doc.doc_type == "markdown"
    assert doc.title == "NIST Sample"
    assert "body" in doc.text


def test_html_loader_preserves_heading_structure(tmp_dir: Path) -> None:
    file_path = tmp_dir / "owasp.html"
    file_path.write_text(
        "<html><body><h1>OWASP</h1><p>Encode output</p></body></html>",
        encoding="utf-8",
    )

    doc = HtmlLoader().load(file_path)

    assert doc.doc_type == "html"
    assert doc.title == "OWASP"
    assert "# OWASP" in doc.text
    assert "Encode output" in doc.text


def test_json_loader_uses_text_field(tmp_dir: Path) -> None:
    file_path = tmp_dir / "cwe.json"
    file_path.write_text(
        '{"title": "CWE-79", "text": "Mitigate using encoding", "metadata": {"tags": ["xss"]}}',
        encoding="utf-8",
    )

    doc = JsonLoader().load(file_path)

    assert doc.doc_type == "json"
    assert doc.title == "CWE-79"
    assert "Mitigate using encoding" in doc.text
    assert doc.metadata["tags"] == ["xss"]


def test_pdf_loader_reads_sample_pdf() -> None:
    doc = PdfLoader().load(Path("data/raw/cwe_79_brief.pdf"))

    assert doc.doc_type == "pdf"
    assert doc.metadata["page_count"] == 1


def test_pdf_loader_reports_malformed_pdf(tmp_dir: Path) -> None:
    file_path = tmp_dir / "bad.pdf"
    file_path.write_bytes(b"not a valid pdf")

    with pytest.raises(DocumentLoadError):
        PdfLoader().load(file_path)
