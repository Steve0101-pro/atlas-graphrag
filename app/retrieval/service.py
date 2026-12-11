from __future__ import annotations

import logging
from typing import Any

from app.core.config import settings
from app.db.pinecone_child_index import PineconeChildIndex
from app.db.repositories.graph_repository import GraphRepository
from app.db.repositories.postgres_repository import PostgresRepository
from app.ingestion.embeddings.embedder import Embedder
from app.retrieval.bm25_search import search_bm25
from app.retrieval.fusion import legacy_max_score_fusion, reciprocal_rank_fusion
from app.retrieval.graph_search import search_graph
from app.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)


class RetrievalService:
    def __init__(
        self,
        postgres_repository: PostgresRepository | None = None,
        pinecone_index: PineconeChildIndex | None = None,
        graph_repository: GraphRepository | None = None,
        embedder: Embedder | None = None,
        fallback_pinecone_index: PineconeChildIndex | None = None,
        fallback_embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self._postgres_repository = postgres_repository
        self._owns_postgres_repository = postgres_repository is None
        self._pinecone_index = pinecone_index
        self._graph_repository = graph_repository
        self._embedder = embedder
        self._fallback_pinecone_index = fallback_pinecone_index
        self._fallback_embedder = fallback_embedder
        self._reranker = reranker

    def close(self) -> None:
        if self._owns_postgres_repository and self._postgres_repository is not None:
            self._postgres_repository.close()
            self._postgres_repository = None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        include_graph: bool = True,
        tenant_id: str = "default",
    ) -> list[dict[str, Any]]:
        postgres = self._postgres()
        child_chunks = postgres.list_children(tenant_id)
        if not child_chunks:
            return []

        vector_matches = self._search_vectors(query, top_k=top_k * 3, tenant_id=tenant_id)
        matched_children = postgres.get_children(
            [str(match["child_id"]) for match in vector_matches],
            tenant_id=tenant_id,
        )
        scores = {
            str(match["child_id"]): float(match["score"])
            for match in vector_matches
        }
        vector_results = [
            {
                **child,
                "child_chunk_id": str(child["child_id"]),
                "score": scores[str(child["child_id"])],
                "kind": "child",
            }
            for child in matched_children
            if str(child["child_id"]) in scores
        ]
        bm25_results = search_bm25(query, child_chunks, top_k=top_k)

        if settings.retrieval_fusion_strategy == "legacy_max":
            ranked = legacy_max_score_fusion(vector_results, bm25_results)
        else:
            ranked = reciprocal_rank_fusion(vector_results, bm25_results)
        combined = {
            str(item["child_chunk_id"]): item
            for item in ranked
        }

        if include_graph:
            active_document_ids = postgres.list_active_document_ids(tenant_id)
            graph_entities = self._graph().list_entities(
                tenant_id,
                active_document_ids=active_document_ids,
            )
            graph_relations = self._graph().list_relations(
                tenant_id,
                active_document_ids=active_document_ids,
            )
            graph_results = search_graph(query, graph_entities, graph_relations, top_k=top_k)
            for result in graph_results:
                combined["graph:" + str(result.get("entity_id") or result.get("relation_id") or result.get("name") or result.get("source", ""))] = {**result, "score": float(result.get("score", 0.0)), "kind": result.get("kind", "graph")}

        ranked = list(combined.values())
        for item in ranked:
            score = float(item.get("score", 0.0))
            item["final_score"] = score

        ranked.sort(key=lambda item: item["final_score"], reverse=True)
        return self._reranker_client().rerank(ranked[: top_k * 3], query)[:top_k]

    def _postgres(self) -> PostgresRepository:
        if self._postgres_repository is None:
            self._postgres_repository = PostgresRepository()
            self._owns_postgres_repository = True
        return self._postgres_repository

    def _pinecone(self) -> PineconeChildIndex:
        if self._pinecone_index is None:
            self._pinecone_index = PineconeChildIndex()
        return self._pinecone_index

    def _fallback_pinecone(self) -> PineconeChildIndex:
        if self._fallback_pinecone_index is None:
            if not settings.pinecone_fallback_index_name:
                raise RuntimeError("PINECONE_FALLBACK_INDEX_NAME is required for fallback retrieval.")
            self._fallback_pinecone_index = PineconeChildIndex(
                index_name=settings.pinecone_fallback_index_name,
                dimension=settings.pinecone_fallback_dimension,
            )
        return self._fallback_pinecone_index

    def _graph(self) -> GraphRepository:
        if self._graph_repository is None:
            self._graph_repository = GraphRepository()
        return self._graph_repository

    def _embedder_client(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(
                model_name=settings.nvidia_embed_model,
                embedding_dim=settings.embed_dim,
            )
        return self._embedder

    def _fallback_embedder_client(self) -> Embedder:
        if self._fallback_embedder is None:
            self._fallback_embedder = Embedder(
                model_name=settings.nvidia_embed_model,
                embedding_dim=settings.pinecone_fallback_dimension,
            )
        return self._fallback_embedder

    def _reranker_client(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    def _search_vectors(
        self,
        query: str,
        top_k: int,
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        try:
            query_embedding = self._embedder_client().embed_query(query)
            matches = self._pinecone().search(
                query_embedding,
                top_k=top_k,
                tenant_id=tenant_id,
            )
        except Exception:
            if not settings.pinecone_fallback_index_name:
                raise
            logger.exception("Primary vector retrieval failed; trying the NVIDIA fallback index.")
            return self._search_fallback(query, top_k, tenant_id)

        if matches or not settings.pinecone_fallback_index_name:
            return matches
        logger.warning("Primary vector retrieval returned no matches; trying the NVIDIA fallback index.")
        return self._search_fallback(query, top_k, tenant_id)

    def _search_fallback(
        self,
        query: str,
        top_k: int,
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        query_embedding = self._fallback_embedder_client().embed_query(query)
        return self._fallback_pinecone().search(
            query_embedding,
            top_k=top_k,
            tenant_id=tenant_id,
        )


service = RetrievalService()


def retrieve_documents(
    query: str,
    top_k: int = 5,
    include_graph: bool = True,
    tenant_id: str = "default",
) -> list[dict[str, Any]]:
    return service.retrieve(
        query,
        top_k=top_k,
        include_graph=include_graph,
        tenant_id=tenant_id,
    )
