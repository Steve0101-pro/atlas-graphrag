from __future__ import annotations

from typing import Any

import httpx

from app.core.ai_gateway import ai_request_options, require_ai_credentials
from app.core.config import settings


class Embedder:
    def __init__(
        self,
        model_name: str | None = None,
        embedding_dim: int | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.model_name = model_name or settings.nvidia_embed_model
        self.embedding_dim = embedding_dim or settings.embed_dim
        self.api_key = api_key or settings.nvidia_api_key
        self.base_url = (base_url or settings.nvidia_api_base_url).rstrip("/")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, input_type="passage")

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, input_type="query")

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []
        require_ai_credentials(self.api_key, "NVIDIA embedding requests")

        url, headers, timeout = ai_request_options(
            path="embeddings",
            direct_base_url=self.base_url,
            api_key=self.api_key,
            timeout=60.0,
            provider=settings.cloudflare_nvidia_integrate_provider,
        )
        response = httpx.post(
            url,
            headers=headers,
            json={
                "input": texts,
                "model": self.model_name,
                "input_type": input_type,
                "encoding_format": "float",
                "truncate": "NONE",
                "dimensions": self.embedding_dim,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        vectors = self._parse_embeddings(response.json(), expected_count=len(texts))
        for vector in vectors:
            if len(vector) != self.embedding_dim:
                raise ValueError(
                    f"Embedding model '{self.model_name}' returned dimension "
                    f"{len(vector)}; expected {self.embedding_dim}."
                )
        return vectors

    @staticmethod
    def _parse_embeddings(payload: Any, expected_count: int) -> list[list[float]]:
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or len(data) != expected_count:
            raise ValueError("NVIDIA embeddings response did not contain one vector per input.")

        indexed_vectors: list[tuple[int, list[float]]] = []
        for position, item in enumerate(data):
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise ValueError("NVIDIA embeddings response contained an invalid vector.")
            index = item.get("index", position)
            if not isinstance(index, int) or index < 0 or index >= expected_count:
                raise ValueError("NVIDIA embeddings response contained an invalid vector index.")
            indexed_vectors.append(
                (index, [float(value) for value in item["embedding"]])
            )

        indexed_vectors.sort(key=lambda item: item[0])
        if [index for index, _ in indexed_vectors] != list(range(expected_count)):
            raise ValueError("NVIDIA embeddings response contained duplicate or missing indices.")
        return [vector for _, vector in indexed_vectors]


def embed_texts(texts: list[str], model_name: str | None = None) -> list[list[float]]:
    return Embedder(model_name=model_name).embed_texts(texts)
