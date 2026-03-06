from __future__ import annotations

from pathlib import Path

from src.ingestion.loaders.base import LoadedDocument


def infer_tags(source_path: Path, title: str) -> list[str]:
    key = f"{source_path.name.lower()} {title.lower()}"
    tags: list[str] = []

    if "nist" in key:
        tags.extend(["nist", "policy"])
    if "owasp" in key:
        tags.extend(["owasp", "application-security"])
    if "cwe" in key:
        tags.extend(["cwe", "weakness"])
    if "xss" in key:
        tags.append("xss")

    deduped: list[str] = []
    for tag in tags:
        if tag not in deduped:
            deduped.append(tag)
    return deduped


def build_document_metadata(loaded: LoadedDocument) -> dict[str, object]:
    metadata = dict(loaded.metadata)
    metadata.setdefault("source", str(loaded.source_path))
    metadata.setdefault("document_type", loaded.doc_type)
    metadata.setdefault("tags", infer_tags(loaded.source_path, loaded.title))
    metadata.setdefault("file_name", loaded.source_path.name)
    return metadata
