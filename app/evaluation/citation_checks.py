from __future__ import annotations

import re
from typing import Any


_CITATION_ID = re.compile(r"^\[(\d+)\]$")
_PROVENANCE_FIELDS = (
    "document_id",
    "parent_id",
    "child_chunk_ids",
    "source_spans",
    "page_numbers",
    "heading_path",
)


def check_citation_provenance(
    citations: list[dict[str, Any]],
    contexts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check that citation records point to the matching retrieved context."""
    errors: list[str] = []
    seen_ids: set[str] = set()

    for index, citation in enumerate(citations):
        citation_id = citation.get("citation_id")
        match = _CITATION_ID.fullmatch(citation_id) if isinstance(citation_id, str) else None
        if match is None:
            errors.append(f"citation[{index}] has an invalid citation_id.")
            continue

        if citation_id in seen_ids:
            errors.append(f"citation {citation_id} is duplicated.")
            continue
        seen_ids.add(citation_id)

        context_index = int(match.group(1)) - 1
        if context_index < 0 or context_index >= len(contexts):
            errors.append(
                f"citation {citation_id} does not refer to an available context."
            )
            continue

        context = contexts[context_index]
        for field in _PROVENANCE_FIELDS:
            expected = context.get(field)
            if field in {"child_chunk_ids", "source_spans", "page_numbers", "heading_path"}:
                expected = expected or []
            if citation.get(field) != expected:
                errors.append(
                    f"citation {citation_id} has mismatched {field} provenance."
                )

    return {
        "valid": not errors,
        "citation_count": len(citations),
        "errors": errors,
    }
