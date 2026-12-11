from __future__ import annotations

import math
import re
from typing import Any


class BM25Search:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def search(self, query: str, chunks: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        if not query or not chunks:
            return []

        query_terms = self._tokenize(query)
        if not query_terms:
            return []

        corpus_size = len(chunks)
        doc_freq: dict[str, int] = {}
        for chunk in chunks:
            terms = set(self._tokenize(chunk.get("text", "")))
            for term in terms:
                doc_freq[term] = doc_freq.get(term, 0) + 1

        results: list[dict[str, Any]] = []
        for chunk in chunks:
            text = chunk.get("text", "")
            tokens = self._tokenize(text)
            if not tokens:
                continue

            doc_length = len(tokens)
            avg_length = sum(len(self._tokenize(item.get("text", ""))) for item in chunks) / max(1, corpus_size)
            score = 0.0
            for term in query_terms:
                if term not in tokens:
                    continue
                tf = tokens.count(term)
                idf = math.log(((corpus_size - doc_freq.get(term, 0) + 0.5) / (doc_freq.get(term, 0) + 0.5)) + 1)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / max(1.0, avg_length)))
                score += idf * (numerator / max(1.0, denominator))

            if score > 0:
                results.append({**chunk, "score": score})

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]

    @staticmethod
    def _tokenize(value: str) -> list[str]:
        return re.findall(r"\b[\w-]+\b", value.lower())


def search_bm25(query: str, chunks: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    return BM25Search().search(query, chunks, top_k=top_k)
