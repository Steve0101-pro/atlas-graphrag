from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
import pytest
from fastapi import HTTPException
from fastapi import FastAPI
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from cryptography.hazmat.primitives.asymmetric import rsa

from app.api.routes.documents import router as documents_router
from app.core import auth
from app.core.config import settings


@pytest.fixture
def signed_access_token(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, Any]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()

    class _SigningKey:
        key = public_key

    class _JwksClient:
        def get_signing_key_from_jwt(self, _token: str) -> _SigningKey:
            return _SigningKey()

    monkeypatch.setattr(auth, "_jwks_client", lambda _issuer: _JwksClient())
    monkeypatch.setattr(settings, "auth0_domain", "example.us.auth0.com")
    monkeypatch.setattr(settings, "auth0_audience", "https://api.example.test")

    def issue_token(claims: dict[str, Any]) -> str:
        now = datetime.now(timezone.utc)
        payload = {
            "iss": "https://example.us.auth0.com/",
            "aud": "https://api.example.test",
            "sub": "auth0|user-1",
            "iat": now,
            "exp": now + timedelta(minutes=5),
            **claims,
        }
        return jwt.encode(payload, private_key, algorithm="RS256")

    return issue_token, public_key


def _credentials(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def test_auth0_token_resolves_verified_subject_and_organization(
    signed_access_token: tuple[Any, Any],
) -> None:
    issue_token, _ = signed_access_token
    principal = auth.authenticate_request(
        _credentials(
            issue_token(
                {
                    "org_id": "org_tenant-a",
                    "permissions": ["query:run", "documents:read"],
                    "scope": "query:read documents:read",
                }
            )
        )
    )

    assert principal.subject == "auth0|user-1"
    assert principal.tenant_id == "org_tenant-a"
    assert principal.permissions == frozenset(
        {"query:run", "query:read", "documents:read"}
    )


def test_auth0_rejects_malformed_permission_claim(
    signed_access_token: tuple[Any, Any],
) -> None:
    issue_token, _ = signed_access_token
    with pytest.raises(HTTPException) as error:
        auth.authenticate_request(
            _credentials(
                issue_token(
                    {
                        "org_id": "org_tenant-a",
                        "permissions": "documents:upload",
                    }
                )
            )
        )

    assert error.value.status_code == 401


def test_auth0_rejects_token_without_organization_membership(
    signed_access_token: tuple[Any, Any],
) -> None:
    issue_token, _ = signed_access_token
    with pytest.raises(HTTPException) as error:
        auth.authenticate_request(_credentials(issue_token({})))

    assert error.value.status_code == 401


def test_auth0_rejects_malformed_token_during_jwks_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _MalformedTokenJwksClient:
        def get_signing_key_from_jwt(self, token: str) -> Any:
            return jwt.get_unverified_header(token)

    monkeypatch.setattr(settings, "auth0_domain", "example.us.auth0.com")
    monkeypatch.setattr(settings, "auth0_audience", "https://api.example.test")
    monkeypatch.setattr(
        auth,
        "_jwks_client",
        lambda _issuer: _MalformedTokenJwksClient(),
    )

    with pytest.raises(HTTPException) as error:
        auth.authenticate_request(_credentials("not-a-jwt"))

    assert error.value.status_code == 401


def test_auth0_rejects_non_organization_tenant_claim(
    signed_access_token: tuple[Any, Any],
) -> None:
    issue_token, _ = signed_access_token
    with pytest.raises(HTTPException) as error:
        auth.authenticate_request(
            _credentials(issue_token({"org_id": "default"}))
        )

    assert error.value.status_code == 403


def test_auth0_rejects_invalid_audience(
    monkeypatch: pytest.MonkeyPatch,
    signed_access_token: tuple[Any, Any],
) -> None:
    issue_token, _ = signed_access_token
    monkeypatch.setattr(settings, "auth0_audience", "https://wrong.example.test")

    with pytest.raises(HTTPException) as error:
        auth.authenticate_request(
            _credentials(issue_token({"org_id": "org_tenant-a"}))
        )

    assert error.value.status_code == 401


def test_auth0_fails_closed_when_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "auth0_domain", None)
    monkeypatch.setattr(settings, "auth0_audience", None)

    with pytest.raises(HTTPException) as error:
        auth.authenticate_request(_credentials("token"))

    assert error.value.status_code == 503


def test_auth0_rejects_non_https_domain_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "auth0_domain", "http://example.us.auth0.com")
    monkeypatch.setattr(settings, "auth0_audience", "https://api.example.test")

    with pytest.raises(HTTPException) as error:
        auth.authenticate_request(_credentials("token"))

    assert error.value.status_code == 503


def test_document_routes_reject_requests_without_bearer_token() -> None:
    app = FastAPI()
    app.include_router(documents_router)
    client = TestClient(app)

    response = client.post(
        "/documents/upload",
        files={"file": ("sample.txt", b"document", "text/plain")},
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_document_member_cannot_upload_without_upload_permission() -> None:
    from app.api.routes import documents as documents_route

    principal = auth.AuthenticatedPrincipal(
        subject="auth0|member",
        tenant_id="org_test",
        permissions=frozenset({"documents:read", "query:run", "query:read"}),
    )
    app = FastAPI()
    app.include_router(documents_route.router)
    app.dependency_overrides[auth.authenticate_request] = lambda: principal
    client = TestClient(app)

    response = client.post(
        "/documents/upload",
        files={"file": ("sample.txt", b"document", "text/plain")},
    )

    assert response.status_code == 403
