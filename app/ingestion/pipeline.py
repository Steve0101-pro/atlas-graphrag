from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.db.pinecone_child_index import PineconeChildIndex
from app.db.repositories.graph_repository import GraphRepository
from app.db.repositories.postgres_repository import PostgresRepository, original_document_bytes
from app.ingestion.chunking.parent_child import ParentChildBuilder
from app.ingestion.chunking.structure_chunker import OffsetTokenizer, StructureChunker
from app.ingestion.embeddings.embedder import Embedder
from app.ingestion.enrichment.context_enricher import enrich_chunk
from app.ingestion.graph_extraction.extractor import GraphExtractor
from app.ingestion.parsers.pymupdf_parser import parse_document


class _TokenizersOffsetTokenizer:
    def __init__(self, tokenizer: Any, name: str) -> None:
        self._tokenizer = tokenizer
        self.name = name

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return self._tokenizer.encode(text, add_special_tokens=False).offsets


class IngestionPipeline:
    def __init__(
        self,
        postgres_repository: PostgresRepository | None = None,
        pinecone_index: PineconeChildIndex | None = None,
        graph_repository: GraphRepository | None = None,
        embedder: Embedder | None = None,
        graph_extractor: GraphExtractor | None = None,
        fallback_pinecone_index: PineconeChildIndex | None = None,
        fallback_embedder: Embedder | None = None,
    ):
        tokenizer = self._load_chunk_tokenizer()
        self.chunker = StructureChunker(
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
            tokenizer=tokenizer,
        )
        self.embedder = (
            embedder
            if embedder is not None
            else Embedder(
                model_name=settings.nvidia_embed_model,
                embedding_dim=settings.embed_dim,
            )
        )
        self.graph_extractor = (
            graph_extractor
            if graph_extractor is not None
            else GraphExtractor(enabled=settings.graph_extraction_enabled)
        )
        self.parent_child_builder = ParentChildBuilder(
            self.chunker,
            parent_chunk_size_tokens=settings.parent_chunk_size_tokens,
        )
        self._postgres_repository = postgres_repository
        self._pinecone_index = pinecone_index
        self._fallback_pinecone_index = fallback_pinecone_index
        self._fallback_embedder = fallback_embedder
        self._graph_repository = graph_repository

    @staticmethod
    def _load_chunk_tokenizer() -> OffsetTokenizer | None:
        tokenizer_id = settings.chunk_tokenizer
        if not tokenizer_id:
            raise RuntimeError(
                "CHUNK_TOKENIZER is required for production ingestion. "
                "Set it to a local tokenizer.json path or explicitly use 'lexical_estimate'."
            )
        if tokenizer_id.strip().lower() == "lexical_estimate":
            return None

        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "The chunk tokenizer dependency 'tokenizers' is not installed."
            ) from exc

        tokenizer_path = Path(tokenizer_id).expanduser()
        if not tokenizer_path.is_absolute():
            tokenizer_path = Path(__file__).resolve().parents[2] / tokenizer_path
        if not tokenizer_path.is_file():
            raise RuntimeError(
                f"Local CHUNK_TOKENIZER file '{tokenizer_path}' does not exist. "
                "Use a local tokenizer.json path or explicitly use 'lexical_estimate'."
            )
        try:
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            return _TokenizersOffsetTokenizer(tokenizer, tokenizer_path.parent.name)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load local CHUNK_TOKENIZER file '{tokenizer_path}'. "
                "Use a valid local tokenizer.json file."
            ) from exc

    def run(self, file_path: str | Path, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._run(file_path, metadata)

    def run_reindex(
        self,
        file_path: str | Path,
        metadata: dict[str, Any],
        logical_document_id: str,
        target_version_id: str,
        version_number: int,
    ) -> dict[str, Any]:
        existing_version = self._postgres().get_document(target_version_id)
        if existing_version and existing_version["indexing_complete"] and existing_version["is_active"]:
            return {
                "document_id": target_version_id,
                "duplicate": False,
                "indexing_complete": True,
            }
        return self._run(
            file_path,
            metadata,
            logical_document_id=logical_document_id,
            target_version_id=target_version_id,
            version_number=version_number,
        )

    def _run(
        self,
        file_path: str | Path,
        metadata: dict[str, Any] | None = None,
        logical_document_id: str | None = None,
        target_version_id: str | None = None,
        version_number: int = 1,
    ) -> dict[str, Any]:
        document_metadata = metadata or {}
        tenant_id = str(document_metadata.get("tenant_id") or "default").strip() or "default"
        original_bytes = original_document_bytes(file_path)
        content_hash = hashlib.sha256(original_bytes).hexdigest()
        postgres = self._postgres()
        existing_document = (
            None
            if target_version_id
            else postgres.find_document_by_content_hash(tenant_id, content_hash)
        )
        if existing_document and existing_document.get("status") == "deleting":
            raise RuntimeError(
                "A matching document is being deleted; retry ingestion after deletion completes."
            )
        if existing_document and existing_document["indexing_complete"]:
            return self._duplicate_result(existing_document)

        document = parse_document(
            file_path,
            parser_name=settings.document_parser,
            tenant_id=tenant_id,
            acl=document_metadata.get("acl"),
            document_id=(
                target_version_id
                or (existing_document["document_id"] if existing_document else None)
            ),
        )
        original_filename = str(document_metadata.get("original_filename") or "").strip()
        if original_filename:
            original_filename = Path(original_filename.replace("\\", "/")).name
            document["title"] = Path(original_filename).stem
            document["source_path"] = original_filename
        parsed_metadata = document["metadata"]
        document_id = parsed_metadata["document_id"]
        document["document_id"] = document_id
        if existing_document:
            document["title"] = existing_document["title"]
            document["source_path"] = existing_document["source_path"]
            persisted_document = postgres.get_document(document_id)
            persisted_metadata = (persisted_document or {}).get("metadata") or {}
            document["metadata"] = dict(persisted_metadata)
        else:
            document["metadata"] = {**document_metadata, **parsed_metadata}
        document["metadata"]["content_hash"] = content_hash
        document["content_hash"] = content_hash

        chunks = self.chunker.chunk(
            document["content"],
            metadata={
                "document_id": document_id,
                "source_path": document["source_path"],
                "tenant_id": tenant_id,
            },
            pages=document.get("pages"),
        )
        enriched_chunks = [enrich_chunk(chunk, document) for chunk in chunks]
        for index, chunk in enumerate(chunks):
            enriched_chunks[index]["chunk_index"] = index
        parents, children = self.parent_child_builder.build(document_id, enriched_chunks)
        child_texts = [child["text"] for child in children]
        embeddings = self.embedder.embed_texts(child_texts)
        fallback_embeddings = (
            self._fallback_embedder_client().embed_texts(child_texts)
            if settings.pinecone_fallback_index_name
            else None
        )
        graph_payload = self.graph_extractor.extract(document["content"])
        if target_version_id:
            persisted = postgres.persist_ingestion(
                document,
                original_bytes,
                parents,
                children,
                logical_document_id=logical_document_id,
                version_number=version_number,
                is_active=False,
            )
        else:
            persisted = postgres.persist_ingestion(
                document,
                original_bytes,
                parents,
                children,
            )
        if not persisted:
            duplicate = postgres.find_document_by_content_hash(tenant_id, content_hash)
            if duplicate is None:
                raise RuntimeError(
                    "Document content hash conflicted during persistence, but the canonical "
                    "document could not be found."
                )
            return self._duplicate_result(duplicate)

        self._pinecone().replace_document_vectors(document_id, children, embeddings)
        if fallback_embeddings is not None:
            self._fallback_pinecone().replace_document_vectors(
                document_id,
                children,
                fallback_embeddings,
            )
        self._graph().replace_document_graph(
            document,
            parents,
            children,
            graph_payload["entities"],
            graph_payload["relations"],
        )
        postgres.mark_ingestion_complete(document_id, content_hash)
        if target_version_id:
            postgres.activate_document_version(logical_document_id or "", document_id)

        return {
            "document_id": document_id,
            "title": document["title"],
            "source_path": document["source_path"],
            "content_hash": content_hash,
            "duplicate": False,
            "indexing_complete": True,
            "parent_count": len(parents),
            "chunk_count": len(children),
            "entity_count": len(graph_payload["entities"]),
            "relation_count": len(graph_payload["relations"]),
            "parents": parents,
            "chunks": children,
        }

    @staticmethod
    def _duplicate_result(document: dict[str, Any]) -> dict[str, Any]:
        return {
            "document_id": document["document_id"],
            "title": document["title"],
            "source_path": document["source_path"],
            "content_hash": document["content_hash"],
            "duplicate": True,
            "indexing_complete": bool(document["indexing_complete"]),
            "parent_count": int(document["parent_count"]),
            "chunk_count": int(document["chunk_count"]),
        }

    def _postgres(self) -> PostgresRepository:
        if self._postgres_repository is None:
            self._postgres_repository = PostgresRepository()
        return self._postgres_repository

    def _pinecone(self) -> PineconeChildIndex:
        if self._pinecone_index is None:
            self._pinecone_index = PineconeChildIndex()
        return self._pinecone_index

    def _fallback_pinecone(self) -> PineconeChildIndex:
        if self._fallback_pinecone_index is None:
            if not settings.pinecone_fallback_index_name:
                raise RuntimeError("PINECONE_FALLBACK_INDEX_NAME is required for fallback storage.")
            self._fallback_pinecone_index = PineconeChildIndex(
                index_name=settings.pinecone_fallback_index_name,
                dimension=settings.pinecone_fallback_dimension,
            )
        return self._fallback_pinecone_index

    def _fallback_embedder_client(self) -> Embedder:
        if self._fallback_embedder is None:
            self._fallback_embedder = Embedder(
                model_name=settings.nvidia_embed_model,
                embedding_dim=settings.pinecone_fallback_dimension,
            )
        return self._fallback_embedder

    def _graph(self) -> GraphRepository:
        if self._graph_repository is None:
            self._graph_repository = GraphRepository()
        return self._graph_repository


def ingest_document(file_path: str | Path, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    return IngestionPipeline().run(file_path, metadata=metadata)
