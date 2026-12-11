from __future__ import annotations

import logging
import os
from typing import Any

import logfire
from fastapi import FastAPI

from app.core.config import settings

LOGGER = logging.getLogger(__name__)
_initialized = False
_logging_handler: logging.Handler | None = None


def _configure_langsmith() -> None:
    enabled = settings.langsmith_tracing and bool(settings.langsmith_api_key)
    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
    os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
    os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project

    if settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    else:
        os.environ.pop("LANGSMITH_API_KEY", None)
    if settings.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    else:
        os.environ.pop("LANGSMITH_ENDPOINT", None)

    if settings.langsmith_tracing and not settings.langsmith_api_key:
        LOGGER.warning("LangSmith tracing is enabled but LANGSMITH_API_KEY is not configured.")


def _scrub_fastapi_request_attributes(
    _request: Any,
    _attributes: dict[str, Any],
) -> dict[str, Any]:
    return {}


def initialize_observability(app: FastAPI | None = None) -> None:
    global _initialized, _logging_handler
    _configure_langsmith()
    if not settings.logfire_enabled:
        return

    if not _initialized:
        token = settings.logfire_token
        logfire.configure(
            send_to_logfire=bool(token),
            token=token,
            console=False,
            service_name=settings.logfire_service_name,
        )
        if not token:
            LOGGER.warning("Logfire export is enabled but LOGFIRE_TOKEN is not configured.")
        _logging_handler = logfire.LogfireLoggingHandler()
        logging.getLogger().addHandler(_logging_handler)
        _initialized = True

    if app is not None:
        logfire.instrument_fastapi(
            app,
            request_attributes_mapper=_scrub_fastapi_request_attributes,
        )
