from __future__ import annotations

from typing import Any

from app.ingestion.chunking.parent_child import ParentChildBuilder
from app.ingestion.chunking.structure_chunker import StructureChunker


def _child(
    index: int,
    text: str,
    heading_path: list[str],
    page_number: int,
) -> dict[str, Any]:
    span = {
        "page_number": page_number,
        "start_offset": 0,
        "end_offset": len(text),
        "block_type": "paragraph",
    }
    return {
        "chunk_index": index,
        "text": text,
        "heading_path": heading_path,
        "page_numbers": [page_number],
        "source_spans": [span],
        "block_types": ["paragraph"],
        "metadata": {
            "document_id": "doc-1",
            "tenant_id": "tenant-a",
            "heading_path": heading_path,
            "page_numbers": [page_number],
            "source_spans": [span],
            "block_types": ["paragraph"],
        },
    }


def test_parent_groups_children_by_section_with_bounded_context() -> None:
    builder = ParentChildBuilder(
        StructureChunker(chunk_size_tokens=8, chunk_overlap_tokens=0),
        parent_chunk_size_tokens=16,
    )
    chunks = [
        _child(0, "One two three four.", ["Section A"], 1),
        _child(1, "Five six seven eight.", ["Section A"], 2),
        _child(2, "New section content.", ["Section B"], 3),
    ]

    parents, children = builder.build("doc-1", chunks)

    assert len(parents) == 2
    assert parents[0]["heading_path"] == ["Section A"]
    assert parents[1]["heading_path"] == ["Section B"]
    assert parents[0]["page_numbers"] == [1, 2]
    assert all(parent["token_count"] <= 16 for parent in parents)
    assert [child["parent_id"] for child in children] == [
        parents[0]["parent_id"],
        parents[0]["parent_id"],
        parents[1]["parent_id"],
    ]
    assert parents[0]["child_ids"] == [
        "doc-1:child:0",
        "doc-1:child:1",
    ]
    assert children[0]["metadata"]["parent_id"] == parents[0]["parent_id"]
    assert children[0]["document_id"] == "doc-1"
    assert len(parents[0]["source_spans"]) == 2


def test_parent_builder_splits_when_configured_token_limit_would_be_exceeded() -> None:
    builder = ParentChildBuilder(
        StructureChunker(chunk_size_tokens=5, chunk_overlap_tokens=0),
        parent_chunk_size_tokens=7,
    )
    chunks = [
        _child(0, "alpha beta gamma delta", ["Section A"], 1),
        _child(1, "epsilon zeta eta theta", ["Section A"], 1),
    ]

    parents, children = builder.build("doc-1", chunks)

    assert len(parents) == 2
    assert [parent["child_ids"] for parent in parents] == [
        ["doc-1:child:0"],
        ["doc-1:child:1"],
    ]
    assert children[0]["parent_id"] != children[1]["parent_id"]


def test_parent_builder_rejects_parent_limit_smaller_than_child_limit() -> None:
    try:
        ParentChildBuilder(
            StructureChunker(chunk_size_tokens=10, chunk_overlap_tokens=0),
            parent_chunk_size_tokens=9,
        )
    except ValueError as exc:
        assert "at least chunk_size_tokens" in str(exc)
    else:
        raise AssertionError("Expected invalid parent size to fail.")
