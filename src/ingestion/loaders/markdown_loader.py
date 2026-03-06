from __future__ import annotations

import re
from pathlib import Path

from src.ingestion.loaders.base import DocumentLoadError, LoadedDocument

_HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


class MarkdownLoader:
    supported_suffixes = (".md", ".markdown")

    def load(self, path: Path) -> LoadedDocument:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise DocumentLoadError(f"Failed to read markdown file: {path}") from exc

        title_match = _HEADING_PATTERN.search(text)
        title = title_match.group(1).strip() if title_match else path.stem.replace("_", " ").title()

        section_titles = [match.group(1).strip() for match in _HEADING_PATTERN.finditer(text)]

        return LoadedDocument(
            source_path=path,
            doc_type="markdown",
            title=title,
            text=text,
            metadata={
                "section_titles": section_titles,
            },
        )
