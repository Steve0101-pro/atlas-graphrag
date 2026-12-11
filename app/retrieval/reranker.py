from __future__ import annotations

import math
from typing import Any

import httpx

from app.core.ai_gateway import ai_request_options, require_ai_credentials
from app.core.config import settings


_MAX_PASSAGES = 512


class Reranker:
    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        truncate: str | None = None,
    ) -> None:
        self.model_name = model_name or settings.nvidia_rerank_model
        self.api_key = (
            api_key if api_key is not None else settings.nvidia_api_key
        )
        self.base_url = (
            base_url or settings.nvidia_rerank_api_base_url
        ).rstrip("/")
        self.truncate = truncate or settings.nvidia_rerank_truncate

    def rerank(
        self,
        results: list[dict[str, Any]],
        query: str,
    ) -> list[dict[str, Any]]:
        if not results:
            return []
        if not query.strip():
            raise ValueError("A non-empty query is required for reranking.")
        if len(results) > _MAX_PASSAGES:
            raise ValueError(
                f"NVIDIA reranking accepts at most {_MAX_PASSAGES} passages per request."
            )
        if settings.cloudflare_ai_gateway_enabled and not (
            settings.cloudflare_nvidia_rerank_provider
            and settings.cloudflare_nvidia_rerank_provider.strip()
        ):
            raise RuntimeError(
                "CLOUDFLARE_NVIDIA_RERANK_PROVIDER must name the Cloudflare "
                "custom provider configured for NVIDIA's reranking endpoint."
            )
        require_ai_credentials(self.api_key, "NVIDIA reranking requests")

        passages = [{"text": self._passage_text(item)} for item in results]
        publisher, separator, model_id = self.model_name.partition("/")
        if not separator or not publisher or not model_id or "/" in model_id:
            raise ValueError(
                "NVIDIA reranking model must use the '<publisher>/<model>' format."
            )
        url, headers, timeout = ai_request_options(
            path=f"retrieval/{publisher}/{model_id}/reranking",
            direct_base_url=self.base_url,
            api_key=self.api_key,
            timeout=60.0,
            provider=settings.cloudflare_nvidia_rerank_provider,
        )
        response = httpx.post(
            url,
            headers=headers,
            json={
                "model": self.model_name,
                "query": {"text": query},
                "passages": passages,
                "truncate": self.truncate,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        rankings = self._parse_rankings(response.json(), len(results))
        return [
            {
                **results[index],
                "rerank_score": score,
                "final_score": score,
            }
            for index, score in rankings
        ]

    @staticmethod
    def _passage_text(item: dict[str, Any]) -> str:
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            return text
        graph_fields = ("name", "type", "label", "source", "relation", "target")
        fallback = " ".join(
            str(item[field]).strip()
            for field in graph_fields
            if item.get(field) is not None and str(item[field]).strip()
        )
        if fallback:
            return fallback
        raise ValueError("Reranking result is missing text or graph description fields.")

    @staticmethod
    def _parse_rankings(
        payload: Any,
        expected_count: int,
    ) -> list[tuple[int, float]]:
        rankings = payload.get("rankings") if isinstance(payload, dict) else None
        if not isinstance(rankings, list) or len(rankings) != expected_count:
            raise ValueError(
                "NVIDIA reranking response must contain one ranking per candidate."
            )

        indexed_scores: list[tuple[int, float]] = []
        for item in rankings:
            if not isinstance(item, dict):
                raise ValueError("NVIDIA reranking response contained an invalid ranking.")
            index = item.get("index")
            logit = item.get("logit")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= expected_count
            ):
                raise ValueError("NVIDIA reranking response contained an invalid passage index.")
            if (
                not isinstance(logit, (int, float))
                or isinstance(logit, bool)
                or not math.isfinite(float(logit))
            ):
                raise ValueError("NVIDIA reranking response contained an invalid relevance score.")
            indexed_scores.append((index, float(logit)))

        if sorted(index for index, _ in indexed_scores) != list(range(expected_count)):
            raise ValueError(
                "NVIDIA reranking response contained duplicate or missing passage indices."
            )
        return sorted(indexed_scores, key=lambda item: item[1], reverse=True)


def rerank_results(results: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    return Reranker().rerank(results, query)
