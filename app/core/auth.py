from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable
from urllib.parse import urlsplit

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient, PyJWKClientConnectionError, PyJWKClientError

from app.core.config import settings


_BEARER = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    subject: str
    tenant_id: str
    permissions: frozenset[str] = frozenset()


@lru_cache(maxsize=4)
def _jwks_client(issuer: str) -> PyJWKClient:
    return PyJWKClient(f"{issuer}.well-known/jwks.json")


def _auth0_issuer(domain: str) -> str:
    normalized_domain = domain.strip().rstrip("/")
    if "://" not in normalized_domain:
        normalized_domain = f"https://{normalized_domain}"
    parsed = urlsplit(normalized_domain)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise ValueError("AUTH0_DOMAIN must be an HTTPS host without a path.")
    return f"https://{parsed.netloc}/"


def authenticate_request(
    credentials: HTTPAuthorizationCredentials | None = Depends(_BEARER),
) -> AuthenticatedPrincipal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A bearer access token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    domain = settings.auth0_domain
    audience = settings.auth0_audience
    if not domain or not audience:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Auth0 authentication is not configured.",
        )

    try:
        issuer = _auth0_issuer(domain)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Auth0 domain configuration is invalid.",
        ) from exc
    try:
        signing_key = _jwks_client(issuer).get_signing_key_from_jwt(
            credentials.credentials
        )
    except PyJWKClientConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Auth0 signing keys are temporarily unavailable.",
        ) from exc
    except PyJWKClientError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The access token is invalid.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The access token is invalid.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    try:
        claims = jwt.decode(
            credentials.credentials,
            signing_key.key,
            algorithms=["RS256"],
            audience=audience,
            issuer=issuer,
            options={"require": ["exp", "iat", "sub", "org_id"]},
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The access token is invalid.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    subject = claims.get("sub")
    organization_id = claims.get("org_id")
    raw_permissions = claims.get("permissions", [])
    raw_scope = claims.get("scope", "")
    if not isinstance(subject, str) or not subject.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The access token has no valid subject.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if (
        not isinstance(organization_id, str)
        or not organization_id.startswith("org_")
        or len(organization_id) <= len("org_")
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="An Auth0 Organization membership is required.",
        )
    if not isinstance(raw_permissions, list) or any(
        not isinstance(permission, str) or not permission.strip()
        for permission in raw_permissions
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The access token has an invalid permissions claim.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not isinstance(raw_scope, str):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The access token has an invalid scope claim.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return AuthenticatedPrincipal(
        subject=subject,
        tenant_id=organization_id,
        permissions=frozenset(raw_permissions).union(raw_scope.split()),
    )


def require_permissions(
    *required_permissions: str,
) -> Callable[..., AuthenticatedPrincipal]:
    def permission_dependency(
        principal: AuthenticatedPrincipal = Depends(authenticate_request),
    ) -> AuthenticatedPrincipal:
        missing_permissions = set(required_permissions) - principal.permissions
        if missing_permissions:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="The access token does not grant the required permission.",
            )
        return principal

    return permission_dependency
