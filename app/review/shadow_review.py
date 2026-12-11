from __future__ import annotations

import atexit
import logging
import re
import threading
from typing import Any

from app.core.config import settings
from app.db.repositories.postgres_repository import PostgresRepository

LOGGER = logging.getLogger(__name__)
_HIGH_IMPACT_PATTERNS = tuple(
    re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
    for term in (
        "approve",
        "approval",
        "compliance violation",
        "due diligence decision",
        "financial decision",
        "fraud",
        "invest",
        "investment",
        "legal action",
        "reject",
        "rejection",
        "risk rating",
        "sanction",
        "sanctioned",
        "sanctioning",
        "sanctions",
        "terminate",
    )
)
_repository_lock = threading.Lock()
_repository: PostgresRepository | None = None


def assess_shadow_review(
    query: str,
    results: list[dict[str, Any]],
    contexts: list[dict[str, Any]],
    answer: str,
    citations: list[dict[str, Any]],
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    if any(pattern.search(query) for pattern in _HIGH_IMPACT_PATTERNS):
        reasons.append("high_impact_query")
    if not contexts:
        reasons.append("no_retrieved_evidence")
    if answer.strip() and not citations:
        reasons.append("answer_without_citations")
    if any(
        not citation.get("document_id") or not citation.get("parent_id")
        for citation in citations
    ):
        reasons.append("citation_missing_source_reference")

    signals = {
        "result_count": len(results),
        "context_count": len(contexts),
        "citation_count": len(citations),
        "answer_present": bool(answer.strip()),
    }
    return bool(reasons), reasons, signals


def record_shadow_review(
    request_id: str,
    tenant_id: str,
    query: str,
    results: list[dict[str, Any]],
    contexts: list[dict[str, Any]],
    answer: str,
    citations: list[dict[str, Any]],
) -> None:
    if not settings.shadow_review_enabled:
        return

    flagged, reasons, signals = assess_shadow_review(
        query,
        results,
        contexts,
        answer,
        citations,
    )
    try:
        _get_repository().record_query_shadow_review(
            request_id=request_id,
            tenant_id=tenant_id,
            flagged=flagged,
            reasons=reasons,
            signals=signals,
        )
    except Exception:
        LOGGER.exception(
            "Could not persist shadow-review assessment for request %s.",
            request_id,
        )
        return

    if flagged:
        LOGGER.info(
            "Shadow-review flag recorded for request %s: %s",
            request_id,
            ",".join(reasons),
        )


def _get_repository() -> PostgresRepository:
    global _repository
    if _repository is None:
        with _repository_lock:
            if _repository is None:
                _repository = PostgresRepository()
    return _repository


def _close_repository() -> None:
    global _repository
    with _repository_lock:
        if _repository is not None:
            _repository.close()
            _repository = None


atexit.register(_close_repository)
