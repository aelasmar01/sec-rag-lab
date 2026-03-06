from __future__ import annotations

import re
from dataclasses import dataclass, field

_TOKEN_PATTERN = re.compile(r"\S+")
_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


@dataclass(slots=True)
class ChunkCandidate:
    content: str
    token_count: int
    start_offset: int
    end_offset: int
    metadata: dict[str, object] = field(default_factory=dict)


def _token_spans(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in _TOKEN_PATTERN.finditer(text)]


def fixed_token_chunk(
    text: str,
    chunk_size: int,
    overlap: int,
    metadata: dict[str, object] | None = None,
    offset_shift: int = 0,
) -> list[ChunkCandidate]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    spans = _token_spans(text)
    if not spans:
        return []

    shared_metadata = metadata or {}
    chunks: list[ChunkCandidate] = []
    step = chunk_size - overlap

    start_index = 0
    while start_index < len(spans):
        end_index = min(start_index + chunk_size, len(spans))
        start_offset = spans[start_index][0]
        end_offset = spans[end_index - 1][1]

        chunks.append(
            ChunkCandidate(
                content=text[start_offset:end_offset],
                token_count=end_index - start_index,
                start_offset=start_offset + offset_shift,
                end_offset=end_offset + offset_shift,
                metadata=dict(shared_metadata),
            )
        )

        if end_index >= len(spans):
            break
        start_index += step

    return chunks


def _extract_sections(text: str) -> list[tuple[str, str, int]]:
    matches = list(_HEADING_PATTERN.finditer(text))
    if not matches:
        return [("full_document", text, 0)]

    sections: list[tuple[str, str, int]] = []
    for idx, match in enumerate(matches):
        section_start = match.start()
        section_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        section_title = match.group(2).strip()
        section_text = text[section_start:section_end].strip()
        if section_text:
            sections.append((section_title, section_text, section_start))

    return sections


def section_aware_chunk(
    text: str,
    chunk_size: int,
    overlap: int,
    metadata: dict[str, object] | None = None,
) -> list[ChunkCandidate]:
    sections = _extract_sections(text)

    chunks: list[ChunkCandidate] = []
    for section_title, section_text, section_start in sections:
        section_meta = dict(metadata or {})
        section_meta["section"] = section_title

        section_chunks = fixed_token_chunk(
            text=section_text,
            chunk_size=chunk_size,
            overlap=overlap,
            metadata=section_meta,
            offset_shift=section_start,
        )

        if section_chunks:
            chunks.extend(section_chunks)

    return chunks
