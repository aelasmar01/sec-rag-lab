from __future__ import annotations

import json
from pathlib import Path

from src.ingestion.loaders.base import DocumentLoadError, LoadedDocument

_TEXT_KEYS = ("raw_text", "text", "content", "body")


class JsonLoader:
    supported_suffixes = (".json",)

    def load(self, path: Path) -> LoadedDocument:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DocumentLoadError(f"Failed to read JSON file: {path}") from exc

        title = path.stem.replace("_", " ").title()
        metadata: dict[str, object] = {}

        if isinstance(payload, dict):
            title = str(payload.get("title", title))

            text_value = ""
            for key in _TEXT_KEYS:
                candidate = payload.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    text_value = candidate
                    break

            if not text_value:
                text_value = json.dumps(payload, ensure_ascii=True, sort_keys=True)

            payload_metadata = payload.get("metadata")
            if isinstance(payload_metadata, dict):
                metadata = payload_metadata

            metadata.setdefault("schema_keys", sorted(payload.keys()))
            text = text_value
        elif isinstance(payload, list):
            text = "\n".join(
                json.dumps(item, ensure_ascii=True, sort_keys=True) for item in payload
            )
            metadata = {"record_count": len(payload)}
        else:
            text = json.dumps(payload, ensure_ascii=True)

        return LoadedDocument(
            source_path=path,
            doc_type="json",
            title=title,
            text=text,
            metadata=metadata,
        )
