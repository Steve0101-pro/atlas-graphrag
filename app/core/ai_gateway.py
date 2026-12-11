from __future__ import annotations

from app.core.config import settings


def require_ai_credentials(api_key: str | None, purpose: str) -> None:
    if settings.cloudflare_ai_gateway_enabled:
        required = {
            "CLOUDFLARE_ACCOUNT_ID": settings.cloudflare_account_id,
            "CLOUDFLARE_AI_GATEWAY_ID": settings.cloudflare_ai_gateway_id,
            "CLOUDFLARE_AI_GATEWAY_TOKEN": settings.cloudflare_ai_gateway_token,
            "NVIDIA_API_KEY": api_key,
        }
        missing = [
            name
            for name, value in required.items()
            if not value or not value.strip()
        ]
        if missing:
            raise RuntimeError(
                "Cloudflare AI Gateway requests require: "
                + ", ".join(missing)
                + "."
            )
        return
    if not api_key:
        raise RuntimeError(f"NVIDIA_API_KEY is required for {purpose}.")


def ai_request_options(
    *,
    path: str,
    direct_base_url: str,
    api_key: str | None,
    timeout: float,
    provider: str | None = None,
) -> tuple[str, dict[str, str], float]:
    request_timeout = min(timeout, settings.ai_request_timeout_seconds)
    if not settings.cloudflare_ai_gateway_enabled:
        return (
            f"{direct_base_url.rstrip('/')}/{path.lstrip('/')}",
            {"Authorization": f"Bearer {api_key or ''}"},
            request_timeout,
        )

    require_ai_credentials(api_key, "AI requests")
    selected_provider = provider or settings.cloudflare_nvidia_integrate_provider
    if not selected_provider or not selected_provider.strip():
        raise RuntimeError(
            "A Cloudflare custom-provider slug is required for AI requests."
        )
    slug = selected_provider.strip()
    if slug.startswith("custom-"):
        raise ValueError(
            "Cloudflare custom-provider settings must contain the slug without "
            "the 'custom-' URL prefix."
        )

    return (
        "https://gateway.ai.cloudflare.com/v1/"
        f"{settings.cloudflare_account_id.strip()}/"
        f"{settings.cloudflare_ai_gateway_id.strip()}/"
        f"custom-{slug}/v1/{path.lstrip('/')}",
        {
            "cf-aig-authorization": (
                f"Bearer {settings.cloudflare_ai_gateway_token.strip()}"
            ),
            "Authorization": f"Bearer {api_key.strip()}",
        },
        request_timeout,
    )
