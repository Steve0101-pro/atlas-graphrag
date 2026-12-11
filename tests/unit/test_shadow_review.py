from __future__ import annotations

from typing import Any

import pytest

from app.api.routes import query as query_route
from app.core.auth import AuthenticatedPrincipal
from app.core.config import settings
from app.db.repositories.postgres_repository import PostgresRepository
from app.review import shadow_review
from app.schemas.query import QueryRequest


_PRINCIPAL = AuthenticatedPrincipal(subject="auth0|user-1", tenant_id="org_test")


def test_shadow_assessment_flags_high_impact_and_weak_evidence_without_content() -> None:
    flagged, reasons, signals = shadow_review.assess_shadow_review(
        "Should we approve this supplier?",
        results=[{"text": "sensitive result text"}],
        contexts=[{"text": "sensitive context text"}],
        answer="Sensitive answer [1].",
        citations=[{"document_id": "doc-1", "parent_id": "parent-1"}],
    )

    assert flagged is True
    assert reasons == ["high_impact_query"]
    assert signals == {
        "result_count": 1,
        "context_count": 1,
        "citation_count": 1,
        "answer_present": True,
    }
    assert "sensitive" not in repr(signals)


def test_shadow_assessment_flags_missing_evidence_and_citations() -> None:
    flagged, reasons, signals = shadow_review.assess_shadow_review(
        "What does this policy say?",
        results=[],
        contexts=[],
        answer="I couldn't find relevant information.",
        citations=[],
    )

    assert flagged is True
    assert reasons == ["no_retrieved_evidence", "answer_without_citations"]
    assert signals["context_count"] == 0
    assert signals["citation_count"] == 0


def test_shadow_assessment_matches_consequential_term_inflections() -> None:
    flagged, reasons, _signals = shadow_review.assess_shadow_review(
        "Should the company be sanctioned?",
        results=[{"text": "source"}],
        contexts=[{"text": "evidence"}],
        answer="The evidence supports this conclusion [1].",
        citations=[{"document_id": "doc-1", "parent_id": "parent-1"}],
    )

    assert flagged is True
    assert reasons == ["high_impact_query"]


def test_shadow_assessment_does_not_flag_grounded_routine_query() -> None:
    flagged, reasons, _signals = shadow_review.assess_shadow_review(
        "What is the company's registered address?",
        results=[{"text": "sensitive result text"}],
        contexts=[{"text": "sensitive context text"}],
        answer="The address is listed in the cited record [1].",
        citations=[{"document_id": "doc-1", "parent_id": "parent-1"}],
    )

    assert flagged is False
    assert reasons == []


def test_synchronous_query_response_is_unchanged_by_shadow_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_state = {
        "results": [{"child_id": "child-1"}],
        "contexts": [{"parent_id": "parent-1"}],
        "answer": "The cited answer [1].",
        "citations": [{"document_id": "doc-1", "parent_id": "parent-1"}],
        "needs_review": False,
    }
    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr(query_route, "_cached_query_response", lambda *_args: None)
    monkeypatch.setattr(query_route, "_admit_query", lambda: None)
    monkeypatch.setattr(query_route, "run_agent", lambda *_args, **_kwargs: agent_state)
    monkeypatch.setattr(
        query_route,
        "_store_query_response",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        query_route,
        "record_shadow_review",
        lambda **kwargs: recorded.append(kwargs),
    )

    response = query_route.query_documents(
        QueryRequest(query="What does the report say?"),
        principal=_PRINCIPAL,
    )

    assert response == {
        "query": "What does the report say?",
        **agent_state,
    }
    assert len(recorded) == 1
    assert recorded[0]["query"] == "What does the report say?"
    assert recorded[0]["results"] == agent_state["results"]


def test_record_shadow_review_persists_signal_only_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Repository:
        recorded: dict[str, Any] | None = None

        def record_query_shadow_review(self, **kwargs: Any) -> None:
            self.recorded = kwargs

    repository = _Repository()
    monkeypatch.setattr(settings, "shadow_review_enabled", True)
    monkeypatch.setattr(shadow_review, "_repository", repository)

    shadow_review.record_shadow_review(
        request_id="3ec3d415-cfc9-41bf-96ee-5c0d0f262ef2",
        tenant_id="tenant-a",
        query="Should we approve this supplier?",
        results=[{"text": "private result"}],
        contexts=[{"text": "private context"}],
        answer="Private answer [1].",
        citations=[{"document_id": "doc-1", "parent_id": "parent-1"}],
    )

    assert repository.recorded is not None
    assert repository.recorded["flagged"] is True
    assert repository.recorded["reasons"] == ["high_impact_query"]
    assert repository.recorded["signals"]["context_count"] == 1
    assert "private" not in repr(repository.recorded)


def test_postgres_shadow_record_uses_idempotent_signal_only_upsert() -> None:
    class _Connection:
        call: tuple[str, tuple[Any, ...]] | None = None

        def __enter__(self) -> _Connection:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def execute(self, query: str, params: tuple[Any, ...]) -> None:
            self.call = (query, params)

    class _Pool:
        def __init__(self) -> None:
            self.connection_instance = _Connection()

        def connection(self) -> _Connection:
            return self.connection_instance

    pool = _Pool()
    repository = PostgresRepository(pool=pool)  # type: ignore[arg-type]
    repository._schema_ready = True

    repository.record_query_shadow_review(
        request_id="3ec3d415-cfc9-41bf-96ee-5c0d0f262ef2",
        tenant_id="tenant-a",
        flagged=True,
        reasons=["high_impact_query"],
        signals={"context_count": 1},
    )

    assert pool.connection_instance.call is not None
    query, params = pool.connection_instance.call
    assert "ON CONFLICT (request_id) DO UPDATE" in query
    assert params == (
        "3ec3d415-cfc9-41bf-96ee-5c0d0f262ef2",
        "tenant-a",
        True,
        '["high_impact_query"]',
        '{"context_count": 1}',
    )


def test_shadow_review_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "shadow_review_enabled", False)
    monkeypatch.setattr(
        shadow_review,
        "_get_repository",
        lambda: pytest.fail("disabled shadow review must not connect to storage"),
    )

    shadow_review.record_shadow_review(
        request_id="3ec3d415-cfc9-41bf-96ee-5c0d0f262ef2",
        tenant_id="default",
        query="Should we approve this?",
        results=[],
        contexts=[],
        answer="",
        citations=[],
    )
