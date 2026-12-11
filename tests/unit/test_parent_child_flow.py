from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Tokenizer, models

from app.core.config import settings
from app.ingestion.embeddings.embedder import Embedder
from app.retrieval.service import RetrievalService


class _FakeEmbedder:
    def __init__(self) -> None:
        self.inputs: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.inputs.append(texts)
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.inputs.append([text])
        return [0.1, 0.2]


class _FakeReranker:
    def rerank(
        self,
        results: list[dict[str, Any]],
        query: str,
    ) -> list[dict[str, Any]]:
        assert query
        return [
            {**result, "rerank_score": float(result.get("score", 0.0))}
            for result in results
        ]


class _FakePostgres:
    def __init__(self) -> None:
        self.document: dict[str, Any] | None = None
        self.parents: list[dict[str, Any]] = []
        self.children: list[dict[str, Any]] = []
        self.content_hash: str | None = None
        self.indexing_complete = False
        self.persist_calls = 0
        self.persisted_version: tuple[str | None, int, bool] | None = None
        self.activated_versions: list[tuple[str, str]] = []

    def persist_ingestion(
        self,
        document: dict[str, Any],
        original_bytes: bytes,
        parents: list[dict[str, Any]],
        children: list[dict[str, Any]],
        logical_document_id: str | None = None,
        version_number: int = 1,
        is_active: bool = True,
    ) -> bool:
        self.persist_calls += 1
        self.document = document
        self.parents = parents
        self.children = children
        self.content_hash = document["content_hash"]
        self.indexing_complete = False
        self.persisted_version = (logical_document_id, version_number, is_active)
        assert original_bytes == b"source bytes"
        return True

    def find_document_by_content_hash(
        self,
        tenant_id: str,
        content_hash: str,
    ) -> dict[str, Any] | None:
        if (
            self.document is None
            or content_hash != self.content_hash
            or tenant_id != self.document["metadata"]["tenant_id"]
        ):
            return None
        return {
            "document_id": self.document["document_id"],
            "title": self.document["title"],
            "source_path": self.document["source_path"],
            "content_hash": content_hash,
            "indexing_complete": self.indexing_complete,
            "status": "active",
            "parent_count": len(self.parents),
            "chunk_count": len(self.children),
        }

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        if self.document is None or self.document["document_id"] != document_id:
            return None
        return self.document

    def mark_ingestion_complete(self, document_id: str, content_hash: str) -> None:
        assert self.document is not None
        assert self.document["document_id"] == document_id
        assert self.content_hash == content_hash
        self.indexing_complete = True

    def activate_document_version(
        self,
        logical_document_id: str,
        version_document_id: str,
    ) -> list[str]:
        assert self.indexing_complete
        self.activated_versions.append((logical_document_id, version_document_id))
        return []


class _FakePinecone:
    def __init__(self, fail: bool = False) -> None:
        self.document_id: str | None = None
        self.children: list[dict[str, Any]] = []
        self.embeddings: list[list[float]] = []
        self.calls = 0
        self.fail = fail

    def replace_document_vectors(
        self,
        document_id: str,
        children: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("temporary vector index failure")
        self.document_id = document_id
        self.children = children
        self.embeddings = embeddings


class _FakeGraphRepository:
    def __init__(self) -> None:
        self.document: dict[str, Any] | None = None
        self.parents: list[dict[str, Any]] = []
        self.children: list[dict[str, Any]] = []
        self.entities: list[dict[str, Any]] = []
        self.relations: list[dict[str, Any]] = []

    def replace_document_graph(
        self,
        document: dict[str, Any],
        parents: list[dict[str, Any]],
        children: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        relations: list[dict[str, Any]],
    ) -> None:
        self.document = document
        self.parents = parents
        self.children = children
        self.entities = entities
        self.relations = relations


class _FakeGraphExtractor:
    def extract(self, _: str) -> dict[str, list[dict[str, Any]]]:
        return {"entities": [{"name": "Policy"}], "relations": []}


def test_ingestion_persists_parent_children_and_indexes_children(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from app.ingestion import pipeline as pipeline_module

    tokenizer_path = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(tokenizer_path))
    monkeypatch.setattr(settings, "chunk_tokenizer", str(tokenizer_path))
    parse_calls = 0

    def fake_parse_document(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal parse_calls
        parse_calls += 1
        return {
            "document_id": "doc-1",
            "title": "Title",
            "source_path": "source.txt",
            "mime_type": "text/plain",
            "content": "Security policies require strong passwords.",
            "pages": [
                {
                    "page_number": 1,
                    "text": "# Security\n\nSecurity policies require strong passwords.",
                }
            ],
            "metadata": {"document_id": "doc-1", "tenant_id": "tenant-a", "acl": []},
        }

    monkeypatch.setattr(pipeline_module, "parse_document", fake_parse_document)
    source_path = tmp_path / "source.txt"
    source_path.write_bytes(b"source bytes")
    postgres = _FakePostgres()
    pinecone = _FakePinecone()
    fallback_pinecone = _FakePinecone()
    graph = _FakeGraphRepository()
    embedder = _FakeEmbedder()
    fallback_embedder = _FakeEmbedder()

    from app.ingestion.pipeline import IngestionPipeline

    pipeline = IngestionPipeline(
        postgres_repository=postgres,  # type: ignore[arg-type]
        pinecone_index=pinecone,  # type: ignore[arg-type]
        fallback_pinecone_index=fallback_pinecone,  # type: ignore[arg-type]
        graph_repository=graph,  # type: ignore[arg-type]
        embedder=embedder,  # type: ignore[arg-type]
        fallback_embedder=fallback_embedder,  # type: ignore[arg-type]
        graph_extractor=_FakeGraphExtractor(),  # type: ignore[arg-type]
    )
    result = pipeline.run(source_path, metadata={"tenant_id": "tenant-a"})

    assert result["parent_count"] == 1
    assert result["chunk_count"] == 1
    assert postgres.document is not None
    assert postgres.parents[0]["child_ids"] == [postgres.children[0]["child_id"]]
    assert pinecone.document_id == "doc-1"
    assert pinecone.children[0]["parent_id"] == postgres.parents[0]["parent_id"]
    assert pinecone.embeddings == [[0.1, 0.2]]
    assert fallback_pinecone.calls == 1
    assert fallback_pinecone.embeddings == [[0.1, 0.2]]
    assert graph.parents == postgres.parents
    assert graph.children == postgres.children
    assert graph.entities == [{"name": "Policy"}]
    assert result["duplicate"] is False
    assert result["indexing_complete"] is True
    assert len(result["content_hash"]) == 64

    duplicate_result = pipeline.run(
        source_path,
        metadata={"tenant_id": "tenant-a", "original_filename": "renamed.txt"},
    )

    assert duplicate_result["duplicate"] is True
    assert duplicate_result["document_id"] == result["document_id"]
    assert duplicate_result["title"] == result["title"]
    assert parse_calls == 1
    assert postgres.persist_calls == 1
    assert len(embedder.inputs) == 1
    assert len(fallback_embedder.inputs) == 1
    assert pinecone.calls == 1
    assert fallback_pinecone.calls == 1
    assert postgres.find_document_by_content_hash(
        "tenant-b", result["content_hash"]
    ) is None

    postgres.indexing_complete = False
    retried_result = pipeline.run(
        source_path,
        metadata={"tenant_id": "tenant-a", "original_filename": "renamed.txt"},
    )

    assert retried_result["duplicate"] is False
    assert retried_result["indexing_complete"] is True
    assert parse_calls == 2
    assert postgres.persist_calls == 2
    assert len(embedder.inputs) == 2
    assert len(fallback_embedder.inputs) == 2
    assert pinecone.calls == 2
    assert fallback_pinecone.calls == 2


@pytest.mark.parametrize("fail_primary", [False, True])
def test_reindex_activates_only_after_every_store_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fail_primary: bool,
) -> None:
    from app.ingestion import pipeline as pipeline_module
    from app.ingestion.pipeline import IngestionPipeline

    tokenizer_path = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(tokenizer_path))
    monkeypatch.setattr(settings, "chunk_tokenizer", str(tokenizer_path))
    monkeypatch.setattr(settings, "pinecone_fallback_index_name", "fallback-index")

    def fake_parse_document(*_: Any, **kwargs: Any) -> dict[str, Any]:
        target_id = kwargs["document_id"]
        return {
            "document_id": target_id,
            "title": "Title",
            "source_path": "source.txt",
            "mime_type": "text/plain",
            "content": "Security policies require strong passwords.",
            "pages": [{"page_number": 1, "text": "Security policies require strong passwords."}],
            "metadata": {
                "document_id": target_id,
                "tenant_id": "tenant-a",
                "acl": [],
            },
        }

    monkeypatch.setattr(pipeline_module, "parse_document", fake_parse_document)
    source_path = tmp_path / "source.txt"
    source_path.write_bytes(b"source bytes")
    postgres = _FakePostgres()
    pinecone = _FakePinecone(fail=fail_primary)
    fallback_pinecone = _FakePinecone()
    graph = _FakeGraphRepository()
    pipeline = IngestionPipeline(
        postgres_repository=postgres,  # type: ignore[arg-type]
        pinecone_index=pinecone,  # type: ignore[arg-type]
        fallback_pinecone_index=fallback_pinecone,  # type: ignore[arg-type]
        graph_repository=graph,  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        fallback_embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        graph_extractor=_FakeGraphExtractor(),  # type: ignore[arg-type]
    )

    if fail_primary:
        with pytest.raises(RuntimeError, match="temporary vector index failure"):
            pipeline.run_reindex(
                source_path,
                {"tenant_id": "tenant-a"},
                logical_document_id="logical-doc",
                target_version_id="version-2",
                version_number=2,
            )
        assert postgres.activated_versions == []
        assert postgres.persisted_version == ("logical-doc", 2, False)
        return

    original_activate = postgres.activate_document_version

    def activate_after_all_stores(logical_id: str, version_id: str) -> list[str]:
        assert pinecone.document_id == "version-2"
        assert fallback_pinecone.document_id == "version-2"
        assert graph.document is not None
        assert graph.document["document_id"] == "version-2"
        return original_activate(logical_id, version_id)

    postgres.activate_document_version = activate_after_all_stores
    result = pipeline.run_reindex(
        source_path,
        {"tenant_id": "tenant-a"},
        logical_document_id="logical-doc",
        target_version_id="version-2",
        version_number=2,
    )

    assert result["document_id"] == "version-2"
    assert postgres.persisted_version == ("logical-doc", 2, False)
    assert postgres.activated_versions == [("logical-doc", "version-2")]


class _FakeRetrievalPostgres:
    def __init__(self) -> None:
        self.child = {
            "child_id": "doc:child:0",
            "chunk_id": "doc:child:0",
            "document_id": "doc",
            "parent_id": "doc:parent:0",
            "text": "Security policies require strong passwords.",
            "parent_text": "The security section provides context and policies.",
            "metadata": {"tenant_id": "tenant-a"},
            "heading_path": ["Security"],
            "page_numbers": [2],
            "source_spans": [{"page_number": 2, "start_offset": 0, "end_offset": 12}],
        }

    def list_children(self, tenant_id: str) -> list[dict[str, Any]]:
        assert tenant_id == "tenant-a"
        return [self.child]

    def get_children(
        self,
        child_ids: list[str],
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        assert tenant_id == "tenant-a"
        return [self.child] if self.child["child_id"] in child_ids else []

    def list_active_document_ids(self, tenant_id: str) -> set[str]:
        assert tenant_id == "tenant-a"
        return {"doc"}


class _FakeRetrievalPinecone:
    def search(self, vector: list[float], top_k: int, tenant_id: str) -> list[dict[str, Any]]:
        assert vector == [0.1, 0.2]
        assert top_k == 6
        assert tenant_id == "tenant-a"
        return [{"child_id": "doc:child:0", "score": 0.9}]


class _UnavailableRetrievalPinecone:
    def search(self, *_: Any, **__: Any) -> list[dict[str, Any]]:
        raise RuntimeError("primary index unavailable")


class _FakeFallbackEmbedder:
    def __init__(self) -> None:
        self.dimensions = 1024

    def embed_query(self, _: str) -> list[float]:
        return [0.2] * self.dimensions


class _FakeFallbackPinecone:
    def search(self, vector: list[float], top_k: int, tenant_id: str) -> list[dict[str, Any]]:
        assert len(vector) == 1024
        assert top_k == 6
        assert tenant_id == "tenant-a"
        return [{"child_id": "doc:child:0", "score": 0.8}]


class _FakeRetrievalGraph:
    def __init__(self) -> None:
        self.active_document_ids: set[str] | None = None

    def list_entities(
        self,
        tenant_id: str,
        active_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        assert tenant_id == "tenant-a"
        self.active_document_ids = active_document_ids
        return []

    def list_relations(
        self,
        tenant_id: str,
        active_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        assert tenant_id == "tenant-a"
        return []


def test_retrieval_uses_pinecone_child_match_and_returns_parent_context() -> None:
    service = RetrievalService(
        postgres_repository=_FakeRetrievalPostgres(),  # type: ignore[arg-type]
        pinecone_index=_FakeRetrievalPinecone(),  # type: ignore[arg-type]
        graph_repository=_FakeRetrievalGraph(),  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    results = service.retrieve(
        "security policy",
        top_k=2,
        include_graph=False,
        tenant_id="tenant-a",
    )

    assert len(results) == 1
    assert results[0]["child_id"] == "doc:child:0"
    assert results[0]["child_chunk_id"] == "doc:child:0"
    assert results[0]["retrieval_sources"] == ["dense", "bm25"]
    assert results[0]["document_id"] == "doc"
    assert results[0]["parent_id"] == "doc:parent:0"
    assert results[0]["parent_text"] == "The security section provides context and policies."
    assert results[0]["source_spans"][0]["page_number"] == 2


def test_retrieval_can_roll_back_to_legacy_max_score_fusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "retrieval_fusion_strategy", "legacy_max")
    service = RetrievalService(
        postgres_repository=_FakeRetrievalPostgres(),  # type: ignore[arg-type]
        pinecone_index=_FakeRetrievalPinecone(),  # type: ignore[arg-type]
        graph_repository=_FakeRetrievalGraph(),  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    results = service.retrieve(
        "security policy",
        top_k=2,
        include_graph=False,
        tenant_id="tenant-a",
    )

    assert len(results) == 1
    assert results[0]["child_chunk_id"] == "doc:child:0"
    assert results[0]["score"] == 0.9
    assert "retrieval_sources" not in results[0]


def test_retrieval_limits_graph_results_to_active_postgres_documents() -> None:
    graph = _FakeRetrievalGraph()
    service = RetrievalService(
        postgres_repository=_FakeRetrievalPostgres(),  # type: ignore[arg-type]
        pinecone_index=_FakeRetrievalPinecone(),  # type: ignore[arg-type]
        graph_repository=graph,  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    service.retrieve("security policy", top_k=2, tenant_id="tenant-a")

    assert graph.active_document_ids == {"doc"}


def test_retrieval_uses_fallback_when_primary_search_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        settings,
        "pinecone_fallback_index_name",
        "fallback-index",
    )
    service = RetrievalService(
        postgres_repository=_FakeRetrievalPostgres(),  # type: ignore[arg-type]
        pinecone_index=_UnavailableRetrievalPinecone(),  # type: ignore[arg-type]
        fallback_pinecone_index=_FakeFallbackPinecone(),  # type: ignore[arg-type]
        graph_repository=_FakeRetrievalGraph(),  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        fallback_embedder=_FakeFallbackEmbedder(),  # type: ignore[arg-type]
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    results = service.retrieve(
        "security policy",
        top_k=2,
        include_graph=False,
        tenant_id="tenant-a",
    )

    assert len(results) == 1
    assert results[0]["child_id"] == "doc:child:0"


def test_embedder_propagates_provider_failures_instead_of_fabricating_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_request(*_: Any, **__: Any) -> Any:
        raise RuntimeError("NVIDIA API unavailable")

    monkeypatch.setattr("app.ingestion.embeddings.embedder.httpx.post", fail_request)

    with pytest.raises(RuntimeError, match="NVIDIA API unavailable"):
        Embedder(embedding_dim=2, api_key="test-key").embed_texts(["child text"])


def test_embedder_sends_nvidia_compatible_embedding_request_and_rejects_wrong_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            if len(request["json"]["input"]) == 1:
                return {"data": [{"index": 0, "embedding": [0.25, 0.5]}]}
            return {
                "data": [
                    {"index": 1, "embedding": [0.75, 1.0]},
                    {"index": 0, "embedding": [0.25, 0.5]},
                ]
            }

    request: dict[str, Any] = {}

    def post(url: str, **kwargs: Any) -> _Response:
        request["url"] = url
        request.update(kwargs)
        return _Response()

    monkeypatch.setattr("app.ingestion.embeddings.embedder.httpx.post", post)
    text = 'quoted "value"\nwith newline'
    embedder = Embedder(
        model_name="nvidia/nemotron-3.5-embed-1b",
        embedding_dim=2,
        api_key="test-key",
    )

    assert embedder.embed_texts([text, "second text"]) == [
        [0.25, 0.5],
        [0.75, 1.0],
    ]
    assert request["url"] == "https://integrate.api.nvidia.com/v1/embeddings"
    assert request["headers"] == {"Authorization": "Bearer test-key"}
    assert request["json"] == {
        "input": [text, "second text"],
        "model": "nvidia/nemotron-3.5-embed-1b",
        "input_type": "passage",
        "encoding_format": "float",
        "truncate": "NONE",
        "dimensions": 2,
    }

    assert embedder.embed_query(text) == [0.25, 0.5]
    assert request["json"]["input_type"] == "query"

    with pytest.raises(ValueError, match="expected 3"):
        Embedder(embedding_dim=3, api_key="test-key").embed_texts([text])
