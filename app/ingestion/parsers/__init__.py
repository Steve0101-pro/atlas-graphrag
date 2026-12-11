from .pymupdf_parser import DocumentParseError, DocumentParser, parse_document

document_parser = DocumentParser()

__all__ = ["DocumentParseError", "DocumentParser", "document_parser", "parse_document"]
