from __future__ import annotations

from pathlib import Path
from typing import cast

from src.ingestion.loaders.base import DocumentLoader
from src.ingestion.loaders.html_loader import HtmlLoader
from src.ingestion.loaders.json_loader import JsonLoader
from src.ingestion.loaders.markdown_loader import MarkdownLoader
from src.ingestion.loaders.pdf_loader import PdfLoader

LOADER_REGISTRY = cast(
    tuple[DocumentLoader, ...],
    (
    MarkdownLoader(),
    HtmlLoader(),
    JsonLoader(),
    PdfLoader(),
    ),
)


def get_loader_for_path(path: Path) -> DocumentLoader | None:
    suffix = path.suffix.lower()
    for loader in LOADER_REGISTRY:
        if suffix in loader.supported_suffixes:
            return loader
    return None


def supported_extensions() -> set[str]:
    return {suffix for loader in LOADER_REGISTRY for suffix in loader.supported_suffixes}
