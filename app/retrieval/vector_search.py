from __future__ import annotations

import math
import re
from typing import Any

from app.ingestion.embeddings.embedder import Embedder


class VectorSearch:
    def search(self, query: str, chunks: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        if not query or not chunks:
            return []

        query_vector = Embedder().embed_query(query)
        results: list[dict[str, Any]] = []

        for chunk in chunks:
            embedding = chunk.get("embedding") or []
            if not embedding:
                embedding = self._keyword_fallback_vector(chunk.get("text", ""))
            score = self._cosine_similarity(query_vector, embedding)
            if score > 0:
                results.append({**chunk, "score": score})

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]

    @staticmethod
    def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        length = min(len(vec_a), len(vec_b))
        numerator = sum(vec_a[i] * vec_b[i] for i in range(length))
        norm_a = math.sqrt(sum(value * value for value in vec_a))
        norm_b = math.sqrt(sum(value * value for value in vec_b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return numerator / (norm_a * norm_b)

    @staticmethod
    def _keyword_fallback_vector(text: str) -> list[float]:
        tokens = re.findall(r"\b[\w-]+\b", text.lower())
        vector = [0.0] * 64
        if not tokens:
            return vector
        for token in tokens:
            value = sum(ord(char) for char in token) % 64
            vector[value] += 1.0
        return vector


def search_vectors(query: str, chunks: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    return VectorSearch().search(query, chunks, top_k=top_k)
