from __future__ import annotations

from src.ingestion.chunking import fixed_token_chunk, section_aware_chunk


def test_fixed_token_chunk_respects_window_and_overlap() -> None:
    text = "one two three four five six seven eight nine ten"

    chunks = fixed_token_chunk(text=text, chunk_size=4, overlap=1)

    assert len(chunks) == 3
    assert chunks[0].token_count == 4
    assert chunks[1].token_count == 4
    assert chunks[2].token_count == 4
    assert chunks[1].content.startswith("four")


def test_section_aware_chunk_splits_by_markdown_headings() -> None:
    text = "# Section A\nA one two three four.\n\n## Section B\nB one two three four."

    chunks = section_aware_chunk(text=text, chunk_size=6, overlap=2)

    sections = [chunk.metadata.get("section") for chunk in chunks]
    assert "Section A" in sections
    assert "Section B" in sections


def test_section_aware_chunk_falls_back_when_no_headings() -> None:
    text = "plain body without heading markers"

    chunks = section_aware_chunk(text=text, chunk_size=4, overlap=1)

    assert len(chunks) >= 1
    assert all(chunk.metadata["section"] == "full_document" for chunk in chunks)
