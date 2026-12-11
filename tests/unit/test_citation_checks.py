from __future__ import annotations

from typing import Any

from app.evaluation.citation_checks import check_citation_provenance


def test_citation_provenance_accepts_matching_retrieved_context() -> None:
    context: dict[str, Any] = {
        "document_id": "doc-1",
        "parent_id": "parent-1",
        "child_chunk_ids": ["child-1"],
        "source_spans": [{"page_number": 2, "start_offset": 4}],
        "page_numbers": [2],
        "heading_path": ["Access"],
    }
    citation = {
        "citation_id": "[1]",
        **context,
    }

    report = check_citation_provenance([citation], [context])

    assert report == {"valid": True, "citation_count": 1, "errors": []}


def test_citation_provenance_reports_unknown_and_mismatched_citations() -> None:
    context: dict[str, Any] = {
        "document_id": "doc-1",
        "parent_id": "parent-1",
        "child_chunk_ids": ["child-1"],
        "source_spans": [],
        "page_numbers": [],
        "heading_path": [],
    }

    report = check_citation_provenance(
        [
            {
                "citation_id": "[1]",
                **context,
                "document_id": "other-document",
            },
            {"citation_id": "[2]"},
        ],
        [context],
    )

    assert report["valid"] is False
    assert report["citation_count"] == 2
    assert any("mismatched document_id" in error for error in report["errors"])
    assert any("available context" in error for error in report["errors"])
