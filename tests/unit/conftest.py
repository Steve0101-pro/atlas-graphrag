from __future__ import annotations

import pytest

from app.core.config import settings


@pytest.fixture(autouse=True)
def disable_cloudflare_gateway_for_unit_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "cloudflare_ai_gateway_enabled", False)
