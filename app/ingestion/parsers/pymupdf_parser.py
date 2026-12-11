from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


class DocumentParseError(ValueError):
    """Raised when a supported file cannot be parsed into page content."""


class DocumentParser:
    _SUPPORTED_SUFFIXES = {".pdf", ".docx", ".html", ".htm", ".txt"}

    def __init__(self, parser_name: str = "pymupdf4llm", conversion_timeout: int = 120) -> None:
        if parser_name not in {"auto", "pymupdf4llm"}:
            raise ValueError(f"Unsupported parser: {parser_name}")
        self.parser_name = parser_name
        self.conversion_timeout = conversion_timeout

    def parse(
        self,
        file_path: str | Path,
        tenant_id: str,
        acl: list[str] | None = None,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id is required and cannot be empty.")

        path = Path(file_path)
        if not path.is_file():
            raise ValueError(f"Provided path is not a file: {path}")
        if path.suffix.lower() not in self._SUPPORTED_SUFFIXES:
            raise DocumentParseError(
                f"Unsupported document type: {path.suffix or '(no extension)'}."
            )

        if path.suffix.lower() == ".pdf":
            pages = self._extract_pages(path)
        else:
            with tempfile.TemporaryDirectory(prefix="agentic-graphrag-") as temp_dir:
                pdf_path = self._convert_to_pdf(path, Path(temp_dir))
                pages = self._extract_pages(pdf_path)

        text = "\n\n".join(str(page.get("text", "")) for page in pages)
        clean_tenant_id = tenant_id.strip()
        clean_acl = sorted({entry.strip() for entry in (acl or []) if entry and entry.strip()})
        return {
            "title": path.stem,
            "source_path": str(path),
            "content": text.strip(),
            "pages": pages,
            "mime_type": self._infer_mime(path),
            "word_count": len(text.split()),
            "metadata": {
                "document_id": document_id or self._generate_document_id(clean_tenant_id, path),
                "tenant_id": clean_tenant_id,
                "acl": clean_acl,
            },
        }

    @staticmethod
    def _find_libreoffice() -> str | None:
        executable = shutil.which("soffice") or shutil.which("libreoffice")
        if executable:
            return executable

        if os.name == "nt":
            program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            candidates = (
                program_files / "LibreOffice" / "program" / "soffice.com",
                program_files / "LibreOffice" / "program" / "soffice.exe",
                Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
                / "LibreOffice"
                / "program"
                / "soffice.com",
                Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
                / "LibreOffice"
                / "program"
                / "soffice.exe",
            )
            for candidate in candidates:
                if candidate.is_file():
                    return str(candidate)
        return None

    def _convert_to_pdf(self, path: Path, output_dir: Path) -> Path:
        libreoffice = self._find_libreoffice()
        if libreoffice is None:
            raise RuntimeError(
                "LibreOffice is required to convert DOCX, HTML, and TXT files to PDF. "
                "Install LibreOffice or add its soffice executable to PATH."
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        profile_dir = output_dir / "libreoffice-profile"
        command = [
            libreoffice,
            f"-env:UserInstallation={profile_dir.as_uri()}",
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(output_dir),
            str(path),
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                check=False,
                text=True,
                timeout=self.conversion_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"LibreOffice timed out converting {path.name} to PDF."
            ) from exc

        pdf_path = output_dir / f"{path.stem}.pdf"
        if result.returncode != 0 or not pdf_path.is_file():
            details = (result.stderr or result.stdout).strip()
            message = f"LibreOffice failed to convert {path.name} to PDF."
            if details:
                message += f" Details: {details}"
            raise RuntimeError(message)
        return pdf_path

    @staticmethod
    def _extract_pages(pdf_path: Path) -> list[dict[str, Any]]:
        try:
            import pymupdf4llm
        except ImportError as exc:
            raise RuntimeError(
                f"PyMuPDF4LLM could not be loaded; it may be missing or blocked by Windows policy: {exc}"
            ) from exc
        try:
            page_chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
        except Exception as exc:
            raise DocumentParseError(
                "Could not parse the document. It may be corrupted, encrypted, or invalid."
            ) from exc
        return [
            {
                "page_number": page.get("metadata", {}).get("page_number", index),
                "text": str(page.get("text", "")),
            }
            for index, page in enumerate(page_chunks, start=1)
        ]

    @staticmethod
    def _generate_document_id(tenant_id: str, path: Path) -> str:
        raw_key = f"{tenant_id}:{path.resolve()}"
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _infer_mime(path: Path) -> str:
        mime_types = {
            ".pdf": "application/pdf",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".html": "text/html",
            ".htm": "text/html",
            ".txt": "text/plain",
        }
        return mime_types[path.suffix.lower()]


def parse_document(
    file_path: str | Path,
    tenant_id: str,
    parser_name: str = "pymupdf4llm",
    acl: list[str] | None = None,
    document_id: str | None = None,
) -> dict[str, Any]:
    parser = DocumentParser(parser_name=parser_name)
    return parser.parse(
        file_path,
        tenant_id=tenant_id,
        acl=acl,
        document_id=document_id,
    )
