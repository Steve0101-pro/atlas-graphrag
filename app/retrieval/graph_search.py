from __future__ import annotations

import re
from typing import Any


class GraphSearch:
    def search(self, query: str, entities: list[dict[str, Any]], relations: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        if not query:
            return []

        query_terms = set(re.findall(r"\b[\w-]+\b", query.lower()))
        if not query_terms:
            return []

        results: list[dict[str, Any]] = []
        for entity in entities:
            text = " ".join([str(entity.get("name", "")), str(entity.get("type", "")), str(entity.get("label", ""))]).lower()
            score = sum(1 for term in query_terms if term in text)
            if score > 0:
                results.append({**entity, "score": score, "kind": "entity"})

        for relation in relations:
            text = " ".join([str(relation.get("source", "")), str(relation.get("relation", "")), str(relation.get("target", ""))]).lower()
            score = sum(1 for term in query_terms if term in text)
            if score > 0:
                results.append({**relation, "score": score, "kind": "relation"})

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]


def search_graph(query: str, entities: list[dict[str, Any]], relations: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    return GraphSearch().search(query, entities, relations, top_k=top_k)
