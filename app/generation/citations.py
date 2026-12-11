from __future__ import annotations

import re
from typing import Any


_REFERENCE_PATTERN = re.compile(r"\[(\d+)\]")


def build_citations(
    answer: str,
    contexts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cited_indexes = list(
        dict.fromkeys(int(match) for match in _REFERENCE_PATTERN.findall(answer))
    )
    if any(index < 1 or index > len(contexts) for index in cited_indexes):
        raise ValueError("Generated answer cited a reference that was not provided.")

    for index in cited_indexes:
        context = contexts[index - 1]
        if not context.get("document_id") or not context.get("parent_id"):
            raise ValueError(
                f"Reference [{index}] is missing its document or parent source ID."
            )

    return [
        {
            "citation_id": f"[{index}]",
            "document_id": contexts[index - 1].get("document_id"),
            "parent_id": contexts[index - 1].get("parent_id"),
            "child_chunk_ids": contexts[index - 1].get("child_chunk_ids", []),
            "source_spans": contexts[index - 1].get("source_spans", []),
            "page_numbers": contexts[index - 1].get("page_numbers", []),
            "heading_path": contexts[index - 1].get("heading_path", []),
        }
        for index in cited_indexes
    ]