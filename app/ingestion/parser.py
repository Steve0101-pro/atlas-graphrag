from __future__ import annotations

from pathlib import Path
from typing import Any

from app.ingestion.parsers.pymupdf_parser import parse_document


class DocumentParser:
    def __init__(self, parser_name: str = "auto") -> None:
        self.parser_name = parser_name

    def parse(self, file_path: str | Path, tenant_id: str | None = None, acl: list[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        result = parse_document(
            file_path,
            parser_name=self.parser_name,
            tenant_id=tenant_id or "default",
            acl=acl,
        )
        text = result.get("content") or ""
        metadata = {
            **result.get("metadata", {}),
            "source_path": result.get("source_path"),
            "mime_type": result.get("mime_type"),
            "word_count": result.get("word_count"),
        }
        output = {
            "text": text,
            "metadata": metadata,
            "title": result.get("title"),
            "source_path": result.get("source_path"),
            "mime_type": result.get("mime_type"),
            "word_count": result.get("word_count"),
        }
        if kwargs:
            output["extra"] = kwargs
        return output


document_parser = DocumentParser()

__all__ = ["DocumentParser", "document_parser"]
