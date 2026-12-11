from __future__ import annotations

from typing import Any

from app.ingestion.chunking.structure_chunker import StructureChunker


class ParentChildBuilder:
    def __init__(
        self,
        chunker: StructureChunker,
        parent_chunk_size_tokens: int = 1536,
    ) -> None:
        if parent_chunk_size_tokens < chunker.chunk_size_tokens:
            raise ValueError(
                "parent_chunk_size_tokens must be at least chunk_size_tokens."
            )
        self.chunker = chunker
        self.parent_chunk_size_tokens = parent_chunk_size_tokens

    def build(
        self,
        document_id: str,
        child_chunks: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        parents: list[dict[str, Any]] = []
        children = [dict(chunk) for chunk in child_chunks]
        current_children: list[dict[str, Any]] = []
        current_heading: tuple[str, ...] | None = None

        def flush() -> None:
            if not current_children:
                return

            parent_index = len(parents)
            parent_id = f"{document_id}:parent:{parent_index}"
            text = "\n\n".join(child["text"] for child in current_children)
            parent_metadata = self._combined_metadata(current_children)
            parent = {
                "parent_id": parent_id,
                "document_id": document_id,
                "parent_index": parent_index,
                "text": text,
                "token_count": self.chunker.count_tokens(text),
                "heading_path": parent_metadata["heading_path"],
                "page_numbers": parent_metadata["page_numbers"],
                "source_spans": parent_metadata["source_spans"],
                "block_types": parent_metadata["block_types"],
                "metadata": parent_metadata,
                "child_ids": [],
            }
            for child in current_children:
                child_index = child["chunk_index"]
                child_id = f"{document_id}:child:{child_index}"
                child["chunk_id"] = child_id
                child["child_id"] = child_id
                child["document_id"] = document_id
                child["parent_id"] = parent_id
                child["metadata"] = {
                    **(child.get("metadata") or {}),
                    "child_id": child_id,
                    "parent_id": parent_id,
                    "document_id": document_id,
                }
                parent["child_ids"].append(child_id)
            parent["metadata"].update(
                {
                    "parent_id": parent_id,
                    "document_id": document_id,
                    "child_ids": list(parent["child_ids"]),
                }
            )
            parents.append(parent)
            current_children.clear()

        for child in children:
            heading = tuple(child.get("heading_path") or ())
            if self.chunker.count_tokens(child["text"]) > self.parent_chunk_size_tokens:
                raise ValueError(
                    "A child chunk exceeds parent_chunk_size_tokens and cannot be assigned."
                )
            if current_children:
                candidate_text = "\n\n".join(
                    [item["text"] for item in current_children] + [child["text"]]
                )
                if (
                    heading != current_heading
                    or self.chunker.count_tokens(candidate_text)
                    > self.parent_chunk_size_tokens
                ):
                    flush()
            current_children.append(child)
            current_heading = heading

        flush()
        return parents, children

    @staticmethod
    def _combined_metadata(children: list[dict[str, Any]]) -> dict[str, Any]:
        first_metadata = dict(children[0].get("metadata") or {})
        source_spans: list[dict[str, Any]] = []
        seen_spans: set[tuple[Any, ...]] = set()
        page_numbers: set[int] = set()
        block_types: list[str] = []
        for child in children:
            for span in child.get("source_spans") or []:
                key = (
                    span.get("page_number"),
                    span.get("start_offset"),
                    span.get("end_offset"),
                    span.get("block_type"),
                )
                if key not in seen_spans:
                    seen_spans.add(key)
                    source_spans.append(dict(span))
                if span.get("page_number") is not None:
                    page_numbers.add(int(span["page_number"]))
            for block_type in child.get("block_types") or []:
                if block_type not in block_types:
                    block_types.append(block_type)

        first_metadata.update(
            {
                "heading_path": list(children[0].get("heading_path") or []),
                "page_numbers": sorted(page_numbers),
                "source_spans": source_spans,
                "block_types": block_types,
                "offset_unit": children[0].get("offset_unit", "unicode_codepoint"),
                "offset_scope": children[0].get("offset_scope", "page_markdown"),
            }
        )
        return first_metadata
