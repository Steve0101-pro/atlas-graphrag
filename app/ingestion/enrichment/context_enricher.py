from __future__ import annotations

from typing import Any


class ContextEnricher:
    def enrich(self, chunk: dict[str, Any], document: dict[str, Any]) -> dict[str, Any]:
        enriched = dict(chunk)
        enriched["document_title"] = document.get("title")
        enriched["source_path"] = document.get("source_path")
        enriched["mime_type"] = document.get("mime_type")
        enriched["section"] = enriched.get("section") or "general"
        enriched["metadata"] = {
            **(chunk.get("metadata") or {}),
            **{
                "document_title": document.get("title"),
                "source_path": document.get("source_path"),
                "mime_type": document.get("mime_type"),
            },
        }
        return enriched


def enrich_chunk(chunk: dict[str, Any], document: dict[str, Any]) -> dict[str, Any]:
    return ContextEnricher().enrich(chunk, document)
