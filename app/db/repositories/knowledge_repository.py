from __future__ import annotations

import json
import uuid
from collections.abc import Iterable
from typing import Any

from app.db.falkordb_client import client


class KnowledgeRepository:
    def __init__(self):
        self._store = {}

    def store_document(self, document: dict[str, Any]) -> dict[str, Any]:
        document_id = document.get("document_id") or str(uuid.uuid4())
        document["document_id"] = document_id
        self._persist("document:" + document_id, document)
        return document

    def store_chunk(self, document_id: str, chunk: dict[str, Any]) -> dict[str, Any]:
        chunk_id = chunk.get("chunk_id") or str(uuid.uuid4())
        chunk["chunk_id"] = chunk_id
        chunk["document_id"] = document_id
        self._persist("chunk:" + chunk_id, chunk)
        self._append_to_list("document:" + document_id + ":chunks", chunk_id)
        return chunk

    def store_graph_entity(self, document_id: str, entity: dict[str, Any]) -> dict[str, Any]:
        entity_id = entity.get("entity_id") or str(uuid.uuid4())
        entity["entity_id"] = entity_id
        entity["document_id"] = document_id
        self._persist("entity:" + entity_id, entity)
        self._append_to_list("document:" + document_id + ":entities", entity_id)
        return entity

    def store_graph_relation(self, document_id: str, relation: dict[str, Any]) -> dict[str, Any]:
        relation_id = relation.get("relation_id") or str(uuid.uuid4())
        relation["relation_id"] = relation_id
        relation["document_id"] = document_id
        self._persist("relation:" + relation_id, relation)
        self._append_to_list("document:" + document_id + ":relations", relation_id)
        return relation

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        raw = self._get("document:" + document_id)
        return json.loads(raw) if raw else None

    def list_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        chunk_ids = self._get_list("document:" + document_id + ":chunks")
        return [json.loads(self._get("chunk:" + chunk_id)) for chunk_id in chunk_ids if self._get("chunk:" + chunk_id)]

    def list_documents(self) -> list[dict[str, Any]]:
        keys = self._keys_with_prefix("document:")
        results: list[dict[str, Any]] = []
        for key in keys:
            raw = self._get(key)
            if raw:
                data = json.loads(raw)
                if isinstance(data, dict):
                    results.append(data)
        return results

    def list_chunks(self) -> list[dict[str, Any]]:
        keys = self._keys_with_prefix("chunk:")
        results: list[dict[str, Any]] = []
        for key in keys:
            raw = self._get(key)
            if raw:
                data = json.loads(raw)
                if isinstance(data, dict):
                    results.append(data)
        return results

    def list_graph_entities(self) -> list[dict[str, Any]]:
        keys = self._keys_with_prefix("entity:")
        results: list[dict[str, Any]] = []
        for key in keys:
            raw = self._get(key)
            if raw:
                data = json.loads(raw)
                if isinstance(data, dict):
                    results.append(data)
        return results

    def list_graph_relations(self) -> list[dict[str, Any]]:
        keys = self._keys_with_prefix("relation:")
        results: list[dict[str, Any]] = []
        for key in keys:
            raw = self._get(key)
            if raw:
                data = json.loads(raw)
                if isinstance(data, dict):
                    results.append(data)
        return results

    def _persist(self, key: str, value: Any) -> None:
        serialized = json.dumps(value)
        if client.ping():
            client.set_value(key, serialized)
        else:
            self._store[key] = serialized

    def _get(self, key: str) -> str | None:
        if client.ping():
            raw = client.get_value(key)
            return raw if raw is not None else None
        return self._store.get(key)

    def _append_to_list(self, key: str, value: Any) -> None:
        if client.ping():
            client.append_to_list(key, value)
        else:
            self._store.setdefault(key, "[]")
            current = json.loads(self._store.get(key, "[]"))
            current.append(value)
            self._store[key] = json.dumps(current)

    def _get_list(self, key: str) -> list[str]:
        if client.ping():
            values = client.get_list(key) or []
            return [str(value) for value in values]
        return json.loads(self._store.get(key, "[]"))

    def _keys_with_prefix(self, prefix: str) -> list[str]:
        if client.ping():
            return [key.decode("utf-8") if isinstance(key, bytes) else str(key) for key in client._client.keys(prefix + "*")]
        return [key for key in self._store.keys() if key.startswith(prefix)]


repository = KnowledgeRepository()
