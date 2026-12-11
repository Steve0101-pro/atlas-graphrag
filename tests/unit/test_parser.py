from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from app.ingestion.parsers.pymupdf_parser import (
    DocumentParseError,
    DocumentParser,
    parse_document,
)


def test_parse_pdf_with_tenant_and_acl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample_file = tmp_path / "notes.pdf"
    sample_file.write_bytes(b"not parsed by the mocked parser")

    parser = DocumentParser()
    monkeypatch.setattr(
        parser,
        "_extract_pages",
        lambda _: [{"page_number": 1, "text": "Hello multi-tenant world."}],
    )

    result = parser.parse(
        sample_file,
        tenant_id="org_123",
        acl=["user:alice", "group:engineering", "user:alice"],
    )

    assert result["title"] == "notes"
    assert result["content"] == "Hello multi-tenant world."
    assert result["mime_type"] == "application/pdf"
    assert result["word_count"] == 3
    assert result["metadata"]["tenant_id"] == "org_123"
    assert result["metadata"]["acl"] == ["group:engineering", "user:alice"]
    assert len(result["metadata"]["document_id"]) == 32


def test_document_id_is_deterministic_and_tenant_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_file = tmp_path / "shared_name.pdf"
    sample_file.write_bytes(b"pdf")
    parser = DocumentParser()
    monkeypatch.setattr(
        parser,
        "_extract_pages",
        lambda _: [{"page_number": 1, "text": "Same document."}],
    )

    res_a1 = parser.parse(sample_file, tenant_id="tenant_a")
    res_a2 = parser.parse(sample_file, tenant_id="tenant_a")
    res_b = parser.parse(sample_file, tenant_id="tenant_b")

    assert res_a1["metadata"]["document_id"] == res_a2["metadata"]["document_id"]
    assert res_a1["metadata"]["document_id"] != res_b["metadata"]["document_id"]


@pytest.mark.parametrize("bad_tenant", ["", "   ", None])
def test_empty_tenant_id_raises_value_error(tmp_path: Path, bad_tenant: str | None) -> None:
    sample_file = tmp_path / "notes.pdf"
    sample_file.write_bytes(b"pdf")

    with pytest.raises(ValueError, match="tenant_id is required"):
        parse_document(sample_file, tenant_id=bad_tenant)  # type: ignore[arg-type]


@pytest.mark.parametrize("suffix", [".docx", ".html", ".htm", ".txt"])
def test_non_pdf_formats_are_converted_then_parsed_by_pymupdf4llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    source = tmp_path / f"source{suffix}"
    source.write_text("source document", encoding="utf-8")
    converted_inputs: list[Path] = []
    converted_outputs: list[Path] = []
    parsed_inputs: list[Path] = []
    parser = DocumentParser()

    def convert(source_path: Path, _output_dir: Path) -> Path:
        converted_inputs.append(source_path)
        converted_pdf = _output_dir / "converted.pdf"
        converted_pdf.write_bytes(b"converted PDF")
        converted_outputs.append(converted_pdf)
        return converted_pdf

    def extract(pdf_path: Path) -> list[dict[str, Any]]:
        parsed_inputs.append(pdf_path)
        return [{"page_number": 1, "text": "Converted with PyMuPDF4LLM."}]

    monkeypatch.setattr(parser, "_convert_to_pdf", convert)
    monkeypatch.setattr(parser, "_extract_pages", extract)

    result = parser.parse(source, tenant_id="tenant_1")

    assert converted_inputs == [source]
    assert parsed_inputs == converted_outputs
    assert result["content"] == "Converted with PyMuPDF4LLM."
    assert result["source_path"] == str(source)
    assert result["mime_type"] == {
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".html": "text/html",
        ".htm": "text/html",
        ".txt": "text/plain",
    }[suffix]


def test_libreoffice_command_converts_input_to_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "quarterly report.docx"
    source.write_text("source", encoding="utf-8")
    output_dir = tmp_path / "converted"
    parser = DocumentParser()
    monkeypatch.setattr(parser, "_find_libreoffice", lambda: "soffice")
    commands: list[list[str]] = []
    timeouts: list[int] = []

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        commands.append(command)
        timeouts.append(int(kwargs["timeout"]))
        output_path = Path(command[command.index("--outdir") + 1]) / "quarterly report.pdf"
        output_path.write_bytes(b"converted")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("app.ingestion.parsers.pymupdf_parser.subprocess.run", fake_run)

    result = parser._convert_to_pdf(source, output_dir)

    assert result == output_dir / "quarterly report.pdf"
    assert result.is_file()
    assert commands[0][0] == "soffice"
    assert "--headless" in commands[0]
    assert commands[0][commands[0].index("--convert-to") + 1] == "pdf"
    assert commands[0][-1] == str(source)
    assert timeouts == [120]


def test_missing_libreoffice_raises_actionable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("source", encoding="utf-8")
    parser = DocumentParser()
    monkeypatch.setattr(parser, "_find_libreoffice", lambda: None)

    with pytest.raises(RuntimeError, match="LibreOffice is required"):
        parser._convert_to_pdf(source, tmp_path / "converted")


def test_pymupdf4llm_is_called_with_pdf_path_and_page_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "document.pdf"
    pdf_path.write_bytes(b"pdf")
    to_markdown = MagicMock(
        return_value=[
            {
                "text": "# Parsed markdown",
                "metadata": {"page_number": 1},
            }
        ]
    )
    monkeypatch.setitem(sys.modules, "pymupdf4llm", SimpleNamespace(to_markdown=to_markdown))

    result = DocumentParser._extract_pages(pdf_path)

    assert result == [{"page_number": 1, "text": "# Parsed markdown"}]
    to_markdown.assert_called_once_with(str(pdf_path), page_chunks=True)


def test_corrupt_pdf_raises_contextual_parse_error_with_original_cause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "corrupt.pdf"
    pdf_path.write_bytes(b"not a valid PDF")

    def fail_parse(path: str, page_chunks: bool) -> None:
        assert path == str(pdf_path)
        assert page_chunks is True
        raise ValueError("invalid document structure")

    monkeypatch.setitem(
        sys.modules,
        "pymupdf4llm",
        SimpleNamespace(to_markdown=fail_parse),
    )

    with pytest.raises(DocumentParseError, match="corrupted, encrypted, or invalid") as error:
        DocumentParser._extract_pages(pdf_path)

    assert isinstance(error.value.__cause__, ValueError)
    assert str(error.value.__cause__) == "invalid document structure"


def test_unsupported_file_type_raises_document_parse_error(tmp_path: Path) -> None:
    source = tmp_path / "archive.zip"
    source.write_bytes(b"not a supported document")

    with pytest.raises(DocumentParseError, match="Unsupported document type: .zip"):
        DocumentParser().parse(source, tenant_id="tenant-a")


def test_missing_file_raises_value_error(tmp_path: Path) -> None:
    missing_file = tmp_path / "does_not_exist.pdf"

    with pytest.raises(ValueError, match="Provided path is not a file"):
        parse_document(missing_file, tenant_id="org_123")
