from __future__ import annotations

from typing import Any


def assemble_parent_contexts(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    contexts: dict[tuple[str, str], dict[str, Any]] = {}
    for result in results:
        child_chunk_id = result.get("child_chunk_id") or result.get("child_id")
        parent_id = result.get("parent_id")
        parent_text = result.get("parent_text")
        if (
            child_chunk_id is None
            or parent_id is None
            or not isinstance(parent_text, str)
            or not parent_text.strip()
        ):
            continue

        document_id = str(result.get("document_id") or "")
        parent_key = (document_id, str(parent_id))
        context = contexts.get(parent_key)
        if context is None:
            context = {
                "document_id": document_id,
                "parent_id": str(parent_id),
                "text": parent_text,
                "parent_metadata": result.get("parent_metadata") or {},
                "child_chunk_ids": [],
                "source_spans": [],
                "page_numbers": [],
                "heading_path": result.get("heading_path") or [],
            }
            contexts[parent_key] = context
        elif context["text"] != parent_text:
            raise RuntimeError(
                f"Conflicting parent text returned for parent '{parent_id}'."
            )

        child_id = str(child_chunk_id)
        if child_id not in context["child_chunk_ids"]:
            context["child_chunk_ids"].append(child_id)
        _append_unique(context["source_spans"], result.get("source_spans") or [])
        _append_unique(context["page_numbers"], result.get("page_numbers") or [])

    return list(contexts.values())


def _append_unique(target: list[Any], values: list[Any]) -> None:
    for value in values:
        if value not in target:
            target.append(value)
