from __future__ import annotations

import re
from typing import Any


class GraphExtractor:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def extract(self, text: str) -> dict[str, list[dict[str, Any]]]:
        if not self.enabled or not text:
            return {"entities": [], "relations": []}

        sentences = re.split(r"(?<=[.!?])\s+", text)
        entities: list[dict[str, Any]] = []
        relations: list[dict[str, Any]] = []
        seen_entities: set[str] = set()

        for sentence in sentences:
            matches = re.findall(r"\b[A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+)*\b", sentence)
            for actual in matches:
                lower = actual.lower()
                if lower in seen_entities:
                    continue
                seen_entities.add(lower)
                entities.append({"name": actual.strip(), "type": "entity", "label": "concept"})

            if " and " in sentence.lower():
                fragments = [fragment.strip() for fragment in sentence.split(" and ") if fragment.strip()]
                for index in range(len(fragments) - 1):
                    source = fragments[index]
                    target = fragments[index + 1]
                    if len(source.split()) <= 10 and len(target.split()) <= 10:
                        relations.append({
                            "source": source,
                            "relation": "related_to",
                            "target": target,
                        })

        return {"entities": entities, "relations": relations}


def extract_graph(text: str, enabled: bool = True) -> dict[str, list[dict[str, Any]]]:
    return GraphExtractor(enabled=enabled).extract(text)
