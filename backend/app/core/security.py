"""JWT authentication, bcrypt password hashing, stateful logout revocation, and user dependencies."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
import uuid

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import RevokedToken, User
from app.db.session import get_db

ALGORITHM = "HS256"
_bearer_scheme = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    pw_bytes = password.encode("utf-8")
    if len(pw_bytes) > 72:
        raise ValueError("Password exceeds maximum UTF-8 byte length (72 bytes).")
    return bcrypt.hashpw(pw_bytes, bcrypt.gensalt(rounds=12)).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify plaintext password against stored bcrypt hash cleanly."""
    try:
        pw_bytes = plain_password.encode("utf-8")
        if len(pw_bytes) > 72:
            return False
        return bcrypt.checkpw(pw_bytes, password_hash.encode("utf-8"))
    except Exception:
        return False


def create_access_token(
    user_id: str,
    email: str,
    expires_minutes: int | None = None,
    token_version: int = 0,
) -> tuple[str, str, datetime]:
    """Create HS256 JWT carrying sub, email, scope='access', tv, jti, iat, and exp."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    ttl = expires_minutes if expires_minutes is not None else settings.access_token_expire_minutes
    exp = now + timedelta(minutes=ttl)
    jti = str(uuid.uuid4())
    payload = {
        "sub": user_id,
        "email": email,
        "scope": "access",
        "tv": int(token_version),
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, settings.secret_key, algorithm=ALGORITHM)
    return token, jti, exp


def create_sse_ticket(
    user_id: str,
    email: str,
    job_id: str,
    ttl_seconds: int = 60,
) -> tuple[str, int]:
    """Issue a short-lived, job-scoped ticket safe for EventSource query strings without exposing full JWTs."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    exp = now + timedelta(seconds=ttl_seconds)
    payload = {
        "sub": user_id,
        "email": email,
        "scope": "sse",
        "job_id": job_id,
        "jti": f"sse-{uuid.uuid4()}",
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    return jwt.encode(payload, settings.secret_key, algorithm=ALGORITHM), ttl_seconds


def decode_access_token(token: str) -> dict[str, Any]:
    """Validate HS256 signature and expiration of a JWT."""
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if not payload.get("sub") or not payload.get("jti"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def _resolve_user_from_token(token: str, db: Session, expected_scope: str = "access") -> tuple[User, dict[str, Any]]:
    payload = decode_access_token(token)
    scope = str(payload.get("scope", "access"))
    if scope != expected_scope:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token scope '{scope}' for this endpoint.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    jti = str(payload["jti"])
    if db.get(RevokedToken, jti) is not None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = db.get(User, str(payload["sub"]))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user no longer exists.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if int(payload.get("tv", 0)) < int(getattr(user, "token_version", 0) or 0):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been revoked due to password change.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user, payload


def get_auth_context(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> tuple[User, dict[str, Any]]:
    """Require valid unrevoked Bearer access JWT and return (User, claims)."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer authorization token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _resolve_user_from_token(credentials.credentials, db, expected_scope="access")


def get_current_user(
    auth_ctx: tuple[User, dict[str, Any]] = Depends(get_auth_context),
) -> User:
    """FastAPI dependency returning the authenticated active User."""
    return auth_ctx[0]


def get_current_user_sse(
    job_id: str,
    ticket: str | None = Query(default=None, description="Short-lived job-scoped SSE ticket from /auth/sse-ticket."),
    token: str | None = Query(default=None, description="Rejected if full access token is passed in URL."),
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Authenticate SSE via Authorization Bearer header OR short-lived job-bound ?ticket=; reject full JWT in URL."""
    if token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Full access tokens are not permitted in URL query parameters; use Authorization header or /auth/sse-ticket.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if credentials and credentials.credentials:
        user, _claims = _resolve_user_from_token(credentials.credentials, db, expected_scope="access")
        return user
    if ticket:
        user, claims = _resolve_user_from_token(ticket, db, expected_scope="sse")
        if claims.get("job_id") != job_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="SSE ticket does not match requested job.",
            )
        return user
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing SSE Bearer header or short-lived SSE ticket.",
        headers={"WWW-Authenticate": "Bearer"},
    )
