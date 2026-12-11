from __future__ import annotations

from typing import Any

import httpx
import pytest

from app.generation.citations import build_citations
from app.generation.llm import NvidiaLLM
from app.generation.prompts import build_user_prompt
from app.core.config import settings


def _contexts() -> list[dict[str, Any]]:
    return [
        {
            "document_id": "doc-1",
            "parent_id": "parent-1",
            "text": "The policy requires MFA.",
            "child_chunk_ids": ["child-1"],
            "source_spans": [{"page_number": 2, "start_offset": 4}],
            "page_numbers": [2],
            "heading_path": ["Access"],
        }
    ]


class _Response:
    def __init__(self, content: str) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {"choices": [{"message": {"content": self.content}}]}


def test_generation_request_uses_configured_primary_and_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> _Response:
        calls.append({"url": url, **kwargs})
        return _Response("MFA is required [1].")

    monkeypatch.setattr("app.generation.llm.httpx.post", fake_post)
    client = NvidiaLLM(
        api_key="test-key",
        base_url="https://nvidia.example/v1/",
        primary_model="primary-model",
        fallback_model="fallback-model",
    )

    answer = client.generate("What is required?", _contexts())

    assert answer == "MFA is required [1]."
    assert calls[0]["url"] == "https://nvidia.example/v1/chat/completions"
    assert calls[0]["json"]["model"] == "primary-model"
    assert "[1] document_id=doc-1; parent_id=parent-1" in calls[0]["json"]["messages"][1]["content"]
    assert "The policy requires MFA." in calls[0]["json"]["messages"][1]["content"]


def test_citation_repair_generation_uses_explicit_repair_instructions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(_url: str, **kwargs: Any) -> _Response:
        calls.append(kwargs)
        return _Response("MFA is required [1].")

    monkeypatch.setattr("app.generation.llm.httpx.post", fake_post)
    client = NvidiaLLM(
        api_key="test-key",
        primary_model="primary-model",
        fallback_model="fallback-model",
    )

    answer = client.generate(
        "What is required?",
        _contexts(),
        citation_repair=True,
    )

    assert answer == "MFA is required [1]."
    system_message = calls[0]["json"]["messages"][0]["content"]
    assert "previous draft did not include valid inline citations" in system_message
    assert "cite every factual claim" in system_message


def test_generation_uses_cloudflare_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(settings, "cloudflare_ai_gateway_enabled", True)
    monkeypatch.setattr(settings, "cloudflare_account_id", "account-123")
    monkeypatch.setattr(settings, "cloudflare_ai_gateway_id", "gateway-test")
    monkeypatch.setattr(settings, "cloudflare_ai_gateway_token", "cloudflare-test-token")
    monkeypatch.setattr(settings, "cloudflare_nvidia_integrate_provider", "nvidia-integrate")

    def fake_post(url: str, **kwargs: Any) -> _Response:
        calls.append({"url": url, **kwargs})
        return _Response("MFA is required [1].")

    monkeypatch.setattr("app.generation.llm.httpx.post", fake_post)
    client = NvidiaLLM(
        api_key="nvidia-test-key",
        primary_model="primary-model",
        fallback_model="fallback-model",
    )

    answer = client.generate("What is required?", _contexts(), tenant_id="tenant-a")

    assert answer == "MFA is required [1]."
    assert calls[0]["url"] == (
        "https://gateway.ai.cloudflare.com/v1/account-123/gateway-test/"
        "custom-nvidia-integrate/v1/chat/completions"
    )
    assert calls[0]["headers"]["cf-aig-authorization"] == "Bearer cloudflare-test-token"
    assert calls[0]["headers"]["Authorization"] == "Bearer nvidia-test-key"


def test_tool_decision_sends_only_allow_listed_function_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class ToolResponse(_Response):
        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "search_knowledge_base",
                                        "arguments": '{"query":"policy exception"}',
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    def fake_post(url: str, **kwargs: Any) -> ToolResponse:
        calls.append({"url": url, **kwargs})
        return ToolResponse("")

    monkeypatch.setattr("app.generation.llm.httpx.post", fake_post)
    client = NvidiaLLM(
        api_key="test-key",
        primary_model="primary-model",
        fallback_model="fallback-model",
        max_retries=0,
    )

    decision = client.request_tool_decision("question", _contexts())

    assert decision == {
        "tool_call": {
            "name": "search_knowledge_base",
            "arguments": '{"query":"policy exception"}',
        }
    }
    assert calls[0]["json"]["tool_choice"] == "auto"
    assert [
        tool["function"]["name"] for tool in calls[0]["json"]["tools"]
    ] == ["search_knowledge_base"]


def test_generation_uses_fallback_when_primary_request_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models: list[str] = []

    def fake_post(_url: str, **kwargs: Any) -> _Response:
        model = kwargs["json"]["model"]
        models.append(model)
        if model == "primary-model":
            raise httpx.ConnectError("primary unavailable")
        return _Response("MFA is required [1].")

    monkeypatch.setattr("app.generation.llm.httpx.post", fake_post)
    client = NvidiaLLM(
        api_key="test-key",
        primary_model="primary-model",
        fallback_model="fallback-model",
        max_retries=0,
    )

    assert client.generate("What is required?", _contexts()) == "MFA is required [1]."
    assert models == ["primary-model", "fallback-model"]


def test_generation_surfaces_failure_when_both_models_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_request(*_args: Any, **_kwargs: Any) -> _Response:
        raise httpx.ConnectError("provider unavailable")

    monkeypatch.setattr("app.generation.llm.httpx.post", fail_request)
    client = NvidiaLLM(
        api_key="test-key",
        primary_model="primary-model",
        fallback_model="fallback-model",
        max_retries=0,
    )

    with pytest.raises(RuntimeError, match="Both configured NVIDIA generation models failed"):
        client.generate("What is required?", _contexts())


def test_generation_retries_transient_provider_failure_with_bounded_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[float] = []

    def fake_post(_url: str, **kwargs: Any) -> _Response:
        calls.append(kwargs["timeout"])
        if len(calls) == 1:
            raise httpx.ConnectError("temporary network failure")
        return _Response("MFA is required [1].")

    monkeypatch.setattr("app.generation.llm.httpx.post", fake_post)
    monkeypatch.setattr("app.generation.llm.time.sleep", lambda _seconds: None)
    client = NvidiaLLM(
        api_key="test-key",
        primary_model="primary-model",
        fallback_model="fallback-model",
        max_retries=1,
        request_timeout_seconds=10,
        operation_deadline_seconds=2,
    )

    assert client.generate("What is required?", _contexts()) == "MFA is required [1]."
    assert len(calls) == 2
    assert all(0 < timeout <= 2 for timeout in calls)


def test_generation_does_not_retry_non_transient_provider_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models: list[str] = []
    request = httpx.Request("POST", "https://nvidia.example/v1/chat/completions")
    bad_request = httpx.HTTPStatusError(
        "bad request",
        request=request,
        response=httpx.Response(400, request=request),
    )

    def fake_post(_url: str, **kwargs: Any) -> _Response:
        model = kwargs["json"]["model"]
        models.append(model)
        if model == "primary-model":
            raise bad_request
        return _Response("MFA is required [1].")

    monkeypatch.setattr("app.generation.llm.httpx.post", fake_post)
    client = NvidiaLLM(
        api_key="test-key",
        primary_model="primary-model",
        fallback_model="fallback-model",
        max_retries=2,
    )

    assert client.generate("What is required?", _contexts()) == "MFA is required [1]."
    assert models == ["primary-model", "fallback-model"]


def test_generation_fails_when_deadline_expires_before_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.generation.llm.time.monotonic",
        lambda: 10.0,
    )
    client = NvidiaLLM(
        api_key="test-key",
        primary_model="primary-model",
        fallback_model="fallback-model",
        operation_deadline_seconds=0,
    )

    with pytest.raises(TimeoutError, match="deadline exceeded"):
        client.generate("What is required?", _contexts())


def test_citations_map_only_referenced_contexts_to_provenance() -> None:
    contexts = _contexts() + [
        {
            "document_id": "doc-2",
            "parent_id": "parent-2",
            "text": "Another source.",
        }
    ]

    citations = build_citations("The policy requires MFA [1].", contexts)

    assert citations == [
        {
            "citation_id": "[1]",
            "document_id": "doc-1",
            "parent_id": "parent-1",
            "child_chunk_ids": ["child-1"],
            "source_spans": [{"page_number": 2, "start_offset": 4}],
            "page_numbers": [2],
            "heading_path": ["Access"],
        }
    ]


def test_citations_reject_references_not_in_supplied_contexts() -> None:
    with pytest.raises(ValueError, match="reference that was not provided"):
        build_citations("Unsupported claim [2].", _contexts())


def test_citations_reject_context_without_source_ids() -> None:
    with pytest.raises(ValueError, match="missing its document or parent source ID"):
        build_citations(
            "The policy requires MFA [1].",
            [{"document_id": "doc-1", "text": "The policy requires MFA."}],
        )


def test_prompt_marks_context_as_untrusted_evidence() -> None:
    prompt = build_user_prompt("What is required?", _contexts())

    assert "What is required?" in prompt
    assert "[1] document_id=doc-1; parent_id=parent-1" in prompt
