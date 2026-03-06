from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup, Tag

from src.ingestion.loaders.base import DocumentLoadError, LoadedDocument


class HtmlLoader:
    supported_suffixes = (".html", ".htm")

    def load(self, path: Path) -> LoadedDocument:
        try:
            html = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise DocumentLoadError(f"Failed to read HTML file: {path}") from exc

        soup = BeautifulSoup(html, "lxml")
        body = soup.body or soup

        lines: list[str] = []
        section_titles: list[str] = []
        for node in body.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li"]):
            text = node.get_text(" ", strip=True)
            if not text:
                continue

            if isinstance(node, Tag) and node.name and node.name.startswith("h"):
                heading_level = int(node.name[1])
                section_titles.append(text)
                lines.append(f"{'#' * heading_level} {text}")
            else:
                lines.append(text)

        title_node = soup.find("title") or soup.find("h1")
        if isinstance(title_node, Tag):
            title = title_node.get_text(" ", strip=True)
        else:
            title = path.stem.replace("_", " ").title()

        return LoadedDocument(
            source_path=path,
            doc_type="html",
            title=title,
            text="\n\n".join(lines),
            metadata={"section_titles": section_titles},
        )
