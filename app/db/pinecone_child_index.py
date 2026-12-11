from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from app.core.config import settings


_MAX_VECTOR_LIST_BATCH_SIZE = 100


class PineconeChildIndex:
    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        dimension: int | None = None,
        client: Any | None = None,
    ) -> None:
        self.index_name = index_name or settings.pinecone_index_name
        self.dimension = dimension or settings.embed_dim
        api_key = api_key or settings.pinecone_api_key
        if client is None and not api_key:
            raise RuntimeError("PINECONE_API_KEY is required for child-vector storage.")
        if not self.index_name:
            raise RuntimeError("PINECONE_INDEX_NAME is required for child-vector storage.")

        if client is None:
            try:
                from pinecone import Pinecone, ServerlessSpec
            except ImportError as exc:
                raise RuntimeError("The Pinecone dependency is not installed.") from exc
            client = Pinecone(api_key=api_key)
            index_names = client.list_indexes().names()
            if self.index_name not in index_names:
                client.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud=settings.pinecone_cloud,
                        region=settings.pinecone_region,
                    ),
                    timeout=settings.pinecone_ready_timeout,
                )
            description = client.describe_index(self.index_name)
            actual_dimension = self._field(description, "dimension")
            if actual_dimension is not None and int(actual_dimension) != self.dimension:
                raise ValueError(
                    f"Pinecone index '{self.index_name}' has dimension {actual_dimension}; "
                    f"the configured embedding dimension is {self.dimension}."
                )

        self._client = client
        self._index = client.Index(self.index_name)

    def replace_document_vectors(
        self,
        document_id: str,
        children: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        self._validate_vectors(children, embeddings)
        stats = self._index.describe_index_stats()
        namespaces = self._field(stats, "namespaces") or {}
        default_namespace = namespaces.get("") or {}
        vector_count = self._field(default_namespace, "vector_count") or 0
        if vector_count:
            self._index.delete(filter={"document_id": {"$eq": document_id}})
        self.upsert_vectors(children, embeddings)

    def upsert_vectors(
        self,
        children: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        self._validate_vectors(children, embeddings)
        vectors = [
            {
                "id": child["child_id"],
                "values": embedding,
                "metadata": self._filterable_metadata(child),
            }
            for child, embedding in zip(children, embeddings)
        ]
        for start in range(0, len(vectors), 100):
            self._index.upsert(vectors=vectors[start : start + 100])

    def _validate_vectors(
        self,
        children: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        if len(children) != len(embeddings):
            raise ValueError("Each child chunk must have exactly one embedding.")
        for child, embedding in zip(children, embeddings):
            if len(embedding) != self.dimension:
                raise ValueError(
                    f"Child '{child['child_id']}' has embedding dimension {len(embedding)}; "
                    f"expected {self.dimension}."
                )

    def delete_document_vectors(self, document_id: str) -> None:
        self._index.delete(filter={"document_id": {"$eq": document_id}})

    def delete_vector_id(self, vector_id: str) -> None:
        self._index.delete(ids=[vector_id], namespace="")

    def fetch_vector_records(self, vector_ids: list[str]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for start in range(0, len(vector_ids), 1000):
            batch = vector_ids[start : start + 1000]
            response = self._index.fetch(ids=batch, namespace="")
            vectors = self._field(response, "vectors") or {}
            for vector_id, vector in vectors.items():
                metadata = self._field(vector, "metadata") or {}
                if not isinstance(metadata, dict):
                    raise RuntimeError(
                        f"Pinecone returned invalid metadata for vector '{vector_id}'."
                    )
                document_id = metadata.get("document_id")
                if not isinstance(document_id, str) or not document_id.strip():
                    document_id = None
                records.append(
                    {
                        "vector_id": str(vector_id),
                        "document_id": document_id,
                        "version_id": document_id,
                        "metadata": metadata,
                    }
                )
        return records

    def update_vector_tenant(self, vector_ids: list[str], tenant_id: str) -> None:
        for vector_id in vector_ids:
            self._index.update(
                id=vector_id,
                set_metadata={"tenant_id": tenant_id},
                namespace="",
            )

    def missing_vector_ids(self, child_ids: list[str]) -> list[str]:
        missing: list[str] = []
        for start in range(0, len(child_ids), 1000):
            batch = child_ids[start : start + 1000]
            response = self._index.fetch(ids=batch)
            vectors = self._field(response, "vectors") or {}
            missing.extend(child_id for child_id in batch if child_id not in vectors)
        return missing

    def iter_vector_id_batches(
        self,
        batch_size: int = _MAX_VECTOR_LIST_BATCH_SIZE,
        prefix: str | None = None,
    ) -> Iterator[list[str]]:
        if not 0 < batch_size <= _MAX_VECTOR_LIST_BATCH_SIZE:
            raise ValueError(
                "Vector listing batch size must be between 1 and "
                f"{_MAX_VECTOR_LIST_BATCH_SIZE}."
            )
        list_options: dict[str, Any] = {"namespace": "", "limit": batch_size}
        if prefix is not None:
            list_options["prefix"] = prefix
        for page in self._index.list(**list_options):
            ids: list[str] = []
            for item in page:
                vector_id = item if isinstance(item, str) else self._field(item, "id")
                if vector_id is None:
                    raise RuntimeError("Pinecone returned a listed vector without an ID.")
                ids.append(str(vector_id))
            if ids:
                yield ids

    def search(
        self,
        vector: list[float],
        top_k: int,
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        if len(vector) != self.dimension:
            raise ValueError(
                f"Query embedding dimension {len(vector)} does not match Pinecone "
                f"index dimension {self.dimension}."
            )
        response = self._index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            filter={"tenant_id": {"$eq": tenant_id}},
        )
        matches = self._field(response, "matches") or []
        return [
            {
                "child_id": self._field(match, "id"),
                "score": float(self._field(match, "score") or 0.0),
                "metadata": self._field(match, "metadata") or {},
            }
            for match in matches
        ]

    def _filterable_metadata(self, child: dict[str, Any]) -> dict[str, Any]:
        metadata = child.get("metadata") or {}
        return {
            "document_id": str(child["document_id"]),
            "parent_id": str(child["parent_id"]),
            "tenant_id": str(metadata.get("tenant_id") or "default"),
            "heading_path": [str(item) for item in child.get("heading_path") or []],
            "page_numbers": [str(item) for item in child.get("page_numbers") or []],
        }

    @staticmethod
    def _field(value: Any, name: str) -> Any:
        if isinstance(value, dict):
            return value.get(name)
        return getattr(value, name, None)
