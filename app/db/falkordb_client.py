from __future__ import annotations

from typing import Any

import redis

from app.core.config import settings


class FalkorDBClient:
    def __init__(self, url: str | None = None):
        self.url = url or settings.falkordb_url
        self._client = redis.Redis.from_url(self.url, decode_responses=True)
        self._memory_store: dict[str, Any] = {}
        self._graph = None

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def set_value(self, key: str, value: Any) -> None:
        if self.ping():
            self._client.set(key, value)
            return
        self._memory_store[key] = value

    def get_value(self, key: str) -> Any:
        if self.ping():
            return self._client.get(key)
        return self._memory_store.get(key)

    def append_to_list(self, key: str, value: Any) -> None:
        if self.ping():
            self._client.rpush(key, value)
            return
        self._memory_store.setdefault(key, []).append(value)

    def get_list(self, key: str) -> list[Any]:
        if self.ping():
            raw_values = self._client.lrange(key, 0, -1)
            return list(raw_values)
        return list(self._memory_store.get(key, []))

    def delete(self, key: str) -> None:
        if self.ping():
            self._client.delete(key)
            return
        self._memory_store.pop(key, None)

    def graph(self):
        if self._graph is None:
            from falkordb import FalkorDB

            self._graph = FalkorDB.from_url(self.url).select_graph(
                settings.falkordb_graph_name
            )
        return self._graph


client = FalkorDBClient()
