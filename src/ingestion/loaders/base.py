from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


class DocumentLoadError(RuntimeError):
    """Raised when a file cannot be parsed by a loader."""


@dataclass(slots=True)
class LoadedDocument:
    source_path: Path
    doc_type: str
    title: str
    text: str
    metadata: dict[str, object] = field(default_factory=dict)


class DocumentLoader(Protocol):
    supported_suffixes: tuple[str, ...]

    def load(self, path: Path) -> LoadedDocument: ...
