from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.ingestion.loaders.base import DocumentLoadError, LoadedDocument


class PdfLoader:
    supported_suffixes = (".pdf",)

    def load(self, path: Path) -> LoadedDocument:
        try:
            reader = PdfReader(str(path))
        except (PdfReadError, OSError) as exc:
            raise DocumentLoadError(f"Failed to read PDF file: {path}") from exc

        page_texts: list[str] = []
        for page in reader.pages:
            page_texts.append(page.extract_text() or "")

        text = "\n\n".join(page_texts).strip()
        title = path.stem.replace("_", " ").title()
        if reader.metadata and reader.metadata.title:
            title = str(reader.metadata.title)

        return LoadedDocument(
            source_path=path,
            doc_type="pdf",
            title=title,
            text=text,
            metadata={
                "page_count": len(reader.pages),
            },
        )
