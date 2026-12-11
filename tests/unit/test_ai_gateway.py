from __future__ import annotations

import pytest

from app.core.ai_gateway import ai_request_options, require_ai_credentials
from app.core.config import settings


def _enable_cloudflare(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "cloudflare_ai_gateway_enabled", True)
    monkeypatch.setattr(settings, "cloudflare_account_id", "account-123")
    monkeypatch.setattr(settings, "cloudflare_ai_gateway_id", "gateway-test")
    monkeypatch.setattr(
        settings,
        "cloudflare_ai_gateway_token",
        "cloudflare-test-token",
    )
    monkeypatch.setattr(settings, "ai_request_timeout_seconds", 20)


def test_cloudflare_routes_chat_requests_with_custom_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_cloudflare(monkeypatch)

    url, headers, timeout = ai_request_options(
        path="chat/completions",
        direct_base_url="https://integrate.api.nvidia.com/v1",
        api_key="nvidia-test-key",
        timeout=30,
        provider="nvidia-integrate",
    )

    assert url == (
        "https://gateway.ai.cloudflare.com/v1/account-123/gateway-test/"
        "custom-nvidia-integrate/v1/chat/completions"
    )
    assert headers == {
        "cf-aig-authorization": "Bearer cloudflare-test-token",
        "Authorization": "Bearer nvidia-test-key",
    }
    assert timeout == 20


def test_cloudflare_routes_reranking_through_its_custom_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_cloudflare(monkeypatch)

    url, _, _ = ai_request_options(
        path="retrieval/nvidia/nemotron-3.5-rerank-8b/reranking",
        direct_base_url="https://ai.api.nvidia.com/v1",
        api_key="nvidia-test-key",
        timeout=60,
        provider="nvidia-rerank",
    )

    assert url == (
        "https://gateway.ai.cloudflare.com/v1/account-123/gateway-test/"
        "custom-nvidia-rerank/v1/retrieval/nvidia/"
        "nemotron-3.5-rerank-8b/reranking"
    )


def test_cloudflare_requires_gateway_and_nvidia_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_cloudflare(monkeypatch)
    monkeypatch.setattr(settings, "cloudflare_ai_gateway_token", None)

    with pytest.raises(RuntimeError, match="CLOUDFLARE_AI_GATEWAY_TOKEN"):
        require_ai_credentials("nvidia-test-key", "test request")


def test_cloudflare_provider_slug_must_not_include_custom_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_cloudflare(monkeypatch)

    with pytest.raises(ValueError, match="without"):
        ai_request_options(
            path="embeddings",
            direct_base_url="https://integrate.api.nvidia.com/v1",
            api_key="nvidia-test-key",
            timeout=30,
            provider="custom-nvidia-integrate",
        )


def test_direct_ai_requests_keep_nvidia_auth_when_cloudflare_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "cloudflare_ai_gateway_enabled", False)
    monkeypatch.setattr(settings, "ai_request_timeout_seconds", 12)

    url, headers, timeout = ai_request_options(
        path="/embeddings",
        direct_base_url="https://integrate.api.nvidia.com/v1/",
        api_key="nvidia-test-key",
        timeout=60,
    )

    assert url == "https://integrate.api.nvidia.com/v1/embeddings"
    assert headers == {"Authorization": "Bearer nvidia-test-key"}
    assert timeout == 12
