from __future__ import annotations

import logging
import time
from typing import Any, Callable

import httpx

from app.agents.tools import TOOL_DEFINITIONS
from app.core.ai_gateway import ai_request_options, require_ai_credentials
from app.core.config import settings
from app.generation.prompts import (
    CITATION_REPAIR_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TOOL_SELECTION_SYSTEM_PROMPT,
    build_user_prompt,
)


logger = logging.getLogger(__name__)


class NvidiaLLM:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        max_retries: int | None = None,
        request_timeout_seconds: float | None = None,
        operation_deadline_seconds: float | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.nvidia_api_key
        self.base_url = (base_url or settings.nvidia_api_base_url).rstrip("/")
        self.primary_model = primary_model or settings.nvidia_primary_model
        self.fallback_model = fallback_model or settings.nvidia_fallback_model
        self.max_retries = (
            settings.agent_generation_max_retries
            if max_retries is None
            else max_retries
        )
        self.request_timeout_seconds = (
            settings.agent_generation_timeout_seconds
            if request_timeout_seconds is None
            else request_timeout_seconds
        )
        self.operation_deadline_seconds = (
            settings.agent_generation_deadline_seconds
            if operation_deadline_seconds is None
            else operation_deadline_seconds
        )

    def generate(
        self,
        query: str,
        contexts: list[dict[str, Any]],
        tenant_id: str = "default",
        citation_repair: bool = False,
    ) -> str:
        require_ai_credentials(self.api_key, "answer generation")
        if not query.strip():
            raise ValueError("A non-empty query is required for answer generation.")
        if not contexts:
            raise ValueError("At least one context is required for answer generation.")

        deadline = time.monotonic() + self.operation_deadline_seconds
        try:
            return self._request_with_recovery(
                self.primary_model,
                deadline,
                lambda timeout: self._request_model(
                    self.primary_model,
                    query,
                    contexts,
                    timeout,
                    tenant_id,
                    system_prompt=(
                        CITATION_REPAIR_SYSTEM_PROMPT
                        if citation_repair
                        else SYSTEM_PROMPT
                    ),
                ),
            )
        except (httpx.HTTPError, ValueError) as primary_error:
            if self.fallback_model == self.primary_model:
                raise
            logger.warning(
                "Primary NVIDIA generation model %s failed; trying fallback %s: %s",
                self.primary_model,
                self.fallback_model,
                primary_error,
            )

        try:
            return self._request_with_recovery(
                self.fallback_model,
                deadline,
                lambda timeout: self._request_model(
                    self.fallback_model,
                    query,
                    contexts,
                    timeout,
                    tenant_id,
                    system_prompt=(
                        CITATION_REPAIR_SYSTEM_PROMPT
                        if citation_repair
                        else SYSTEM_PROMPT
                    ),
                ),
            )
        except (httpx.HTTPError, ValueError) as fallback_error:
            raise RuntimeError(
                "Both configured NVIDIA generation models failed."
            ) from fallback_error

    def request_tool_decision(
        self,
        query: str,
        contexts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        require_ai_credentials(self.api_key, "answer generation")
        if not query.strip():
            raise ValueError("A non-empty query is required for answer generation.")
        if not contexts:
            raise ValueError("At least one context is required for tool selection.")

        models = [self.primary_model]
        if self.fallback_model != self.primary_model:
            models.append(self.fallback_model)
        deadline = time.monotonic() + self.operation_deadline_seconds
        last_error: httpx.HTTPError | ValueError | None = None
        for index, model in enumerate(models):
            try:
                return self._request_with_recovery(
                    model,
                    deadline,
                    lambda timeout: self._request_tool_decision_model(
                        model, query, contexts, timeout
                    ),
                )
            except (httpx.HTTPError, ValueError) as error:
                last_error = error
                if index + 1 < len(models):
                    logger.warning(
                        "NVIDIA generation model %s failed during tool selection; "
                        "trying fallback %s: %s",
                        model,
                        models[index + 1],
                        error,
                    )
        raise RuntimeError(
            "Both configured NVIDIA generation models failed during tool selection."
        ) from last_error

    def _request_tool_decision_model(
        self,
        model: str,
        query: str,
        contexts: list[dict[str, Any]],
        timeout: float,
    ) -> dict[str, Any]:
        url, headers, timeout = ai_request_options(
            path="chat/completions",
            direct_base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout,
            provider=settings.cloudflare_nvidia_integrate_provider,
        )
        response = httpx.post(
            url,
            headers=headers,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": TOOL_SELECTION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_user_prompt(query, contexts),
                    },
                ],
                "tools": TOOL_DEFINITIONS,
                "tool_choice": "auto",
                "temperature": 0.2,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices") if isinstance(payload, dict) else None
        message = choices[0].get("message") if isinstance(choices, list) and choices else None
        if not isinstance(message, dict):
            raise ValueError(
                f"NVIDIA generation response from {model} had no assistant message."
            )
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            if not isinstance(tool_calls, list) or len(tool_calls) != 1:
                raise ValueError("The model may request at most one tool call.")
            call = tool_calls[0]
            function = call.get("function") if isinstance(call, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            arguments = function.get("arguments") if isinstance(function, dict) else None
            if not isinstance(name, str) or not isinstance(arguments, (str, dict)):
                raise ValueError("The model returned an invalid tool call.")
            return {"tool_call": {"name": name, "arguments": arguments}}

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"NVIDIA generation response from {model} had no answer content."
            )
        return {"answer": content.strip()}

    def _request_model(
        self,
        model: str,
        query: str,
        contexts: list[dict[str, Any]],
        timeout: float,
        tenant_id: str,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> str:
        url, headers, timeout = ai_request_options(
            path="chat/completions",
            direct_base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout,
            provider=settings.cloudflare_nvidia_integrate_provider,
        )
        response = httpx.post(
            url,
            headers=headers,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": build_user_prompt(query, contexts),
                    },
                ],
                "temperature": 0.2,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices") if isinstance(payload, dict) else None
        message = choices[0].get("message") if isinstance(choices, list) and choices else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"NVIDIA generation response from {model} had no answer content."
            )
        return content.strip()

    def _request_with_recovery(
        self,
        model: str,
        deadline: float,
        request: Callable[[float], Any],
    ) -> Any:
        for attempt in range(self.max_retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"NVIDIA generation deadline exceeded for model {model}."
                )
            try:
                return request(min(self.request_timeout_seconds, remaining))
            except httpx.HTTPError as error:
                if (
                    not self._is_transient_provider_error(error)
                    or attempt >= self.max_retries
                ):
                    raise

                backoff_seconds = min(0.25 * (2**attempt), 1.0)
                remaining = deadline - time.monotonic()
                if remaining <= backoff_seconds:
                    raise TimeoutError(
                        f"NVIDIA generation deadline exceeded for model {model}."
                    ) from error
                logger.warning(
                    "Transient NVIDIA generation failure for model %s; "
                    "retrying attempt %s of %s: %s",
                    model,
                    attempt + 2,
                    self.max_retries + 1,
                    error,
                )
                time.sleep(backoff_seconds)
        raise RuntimeError("NVIDIA generation retry loop ended unexpectedly.")

    @staticmethod
    def _is_transient_provider_error(error: httpx.HTTPError) -> bool:
        if isinstance(error, (httpx.TimeoutException, httpx.NetworkError)):
            return True
        if isinstance(error, httpx.HTTPStatusError):
            return error.response.status_code in {408, 425, 429} or (
                500 <= error.response.status_code <= 599
            )
        return False


def generate_text(
    query: str,
    contexts: list[dict[str, Any]],
    tenant_id: str = "default",
    citation_repair: bool = False,
) -> str:
    return NvidiaLLM().generate(
        query,
        contexts,
        tenant_id,
        citation_repair=citation_repair,
    )


def request_tool_decision(
    query: str,
    contexts: list[dict[str, Any]],
) -> dict[str, Any]:
    return NvidiaLLM().request_tool_decision(query, contexts)