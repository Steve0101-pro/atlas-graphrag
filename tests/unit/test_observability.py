from __future__ import annotations

import logging
import os
from typing import Any

import pytest
from fastapi import FastAPI

from app.core import observability
from app.core.config import settings


@pytest.fixture(autouse=True)
def reset_observability_state() -> Any:
    observability._initialized = False
    yield
    if observability._logging_handler is not None:
        logging.getLogger().removeHandler(observability._logging_handler)
    observability._logging_handler = None


def test_missing_credentials_disable_export_and_scrub_fastapi_attributes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    configure_calls: list[dict[str, Any]] = []
    instrumented_apps: list[tuple[Any, Any]] = []
    monkeypatch.setattr(settings, "langsmith_tracing", True)
    monkeypatch.setattr(settings, "langsmith_api_key", None)
    monkeypatch.setattr(settings, "logfire_enabled", True)
    monkeypatch.setattr(settings, "logfire_token", None)
    monkeypatch.setattr(observability.logfire, "configure", lambda **kwargs: configure_calls.append(kwargs))
    monkeypatch.setattr(observability.logfire, "LogfireLoggingHandler", logging.NullHandler)
    monkeypatch.setattr(
        observability.logfire,
        "instrument_fastapi",
        lambda app, **kwargs: instrumented_apps.append((app, kwargs["request_attributes_mapper"])),
    )
    app = FastAPI()

    observability.initialize_observability(app)

    assert configure_calls == [
        {
            "send_to_logfire": False,
            "token": None,
            "console": False,
            "service_name": settings.logfire_service_name,
        }
    ]
    assert instrumented_apps[0][0] is app
    assert instrumented_apps[0][1](object(), {"fastapi.arguments": "sensitive"}) == {}
    assert observability._initialized is True
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"
    assert "LANGSMITH_API_KEY is not configured" in caplog.text
    assert "LOGFIRE_TOKEN is not configured" in caplog.text


def test_credentials_enable_export_and_are_propagated_to_langsmith(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(settings, "langsmith_tracing", True)
    monkeypatch.setattr(settings, "langsmith_api_key", "test-langsmith-key")
    monkeypatch.setattr(settings, "langsmith_project", "test-project")
    monkeypatch.setattr(settings, "langsmith_endpoint", "https://example.invalid")
    monkeypatch.setattr(settings, "logfire_enabled", True)
    monkeypatch.setattr(settings, "logfire_token", "test-logfire-token")
    monkeypatch.setattr(observability.logfire, "configure", lambda **kwargs: configure_calls.append(kwargs))
    monkeypatch.setattr(observability.logfire, "LogfireLoggingHandler", logging.NullHandler)
    monkeypatch.setattr(observability.logfire, "instrument_fastapi", lambda *_args, **_kwargs: None)

    observability.initialize_observability()

    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "test-langsmith-key"
    assert os.environ["LANGSMITH_PROJECT"] == "test-project"
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://example.invalid"
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"
    assert configure_calls == [
        {
            "send_to_logfire": True,
            "token": "test-logfire-token",
            "console": False,
            "service_name": "agentic-graphrag",
        }
    ]
