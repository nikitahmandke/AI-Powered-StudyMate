"""Authentication endpoints: register, login, stateful JWT logout, and current profile."""

from __future__ import annotations

from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.rate_limit import rate_limit_dependency
from app.core.security import (
    create_access_token,
    create_sse_ticket,
    get_auth_context,
    get_current_user,
    hash_password,
    verify_password,
)
from app.db.models import BackgroundJob, RevokedToken, User
from app.db.session import get_db
from app.schemas.contracts import (
    AuthTokenResponse,
    ChangePasswordRequest,
    ChangePasswordResponse,
    SSETicketRequest,
    SSETicketResponse,
    UserLoginRequest,
    UserProfileResponse,
    UserProfileUpdateRequest,
    UserRegisterRequest,
)

router = APIRouter(prefix="/auth", tags=["auth"])


def _issue_token_response(user: User) -> AuthTokenResponse:
    settings = get_settings()
    token, _jti, _exp = create_access_token(
        user_id=user.id,
        email=user.email,
        token_version=int(getattr(user, "token_version", 0) or 0),
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in_seconds=settings.access_token_expire_minutes * 60,
        user=UserProfileResponse.model_validate(user),
    )


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_dependency("auth", 30))],
    summary="Register a new student account",
)
def register_user(payload: UserRegisterRequest, db: Session = Depends(get_db)) -> AuthTokenResponse:
    normalized_email = payload.email.strip().lower()
    if db.query(User).filter(User.email == normalized_email).first() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An account with this email already exists.")

    user = User(
        email=normalized_email,
        password_hash=hash_password(payload.password),
        full_name=payload.full_name,
        consent_accepted_at=datetime.now(timezone.utc) if payload.consent_accepted else None,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return _issue_token_response(user)


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    dependencies=[Depends(rate_limit_dependency("auth", 30))],
    summary="Authenticate user credentials and issue a Bearer JWT",
)
def login_user(payload: UserLoginRequest, db: Session = Depends(get_db)) -> AuthTokenResponse:
    normalized_email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == normalized_email).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _issue_token_response(user)


@router.post("/logout", summary="Revoke current JWT token")
def logout_user(
    auth_ctx: tuple[User, dict] = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    user, claims = auth_ctx
    jti = str(claims["jti"])
    if db.get(RevokedToken, jti) is None:
        exp_ts = int(claims.get("exp", 0))
        exp_dt = datetime.fromtimestamp(exp_ts, tz=timezone.utc) if exp_ts else datetime.now(timezone.utc)
        db.add(RevokedToken(jti=jti, user_id=user.id, expires_at=exp_dt))
        db.commit()
    return {"status": "logged_out"}


@router.get("/me", response_model=UserProfileResponse, summary="Return authenticated user profile")
def get_me(current_user: User = Depends(get_current_user)) -> UserProfileResponse:
    return UserProfileResponse.model_validate(current_user)


@router.patch(
    "/me",
    response_model=UserProfileResponse,
    dependencies=[Depends(rate_limit_dependency("auth", 30))],
    summary="Update authenticated user's full name and email",
)
def update_me(
    payload: UserProfileUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserProfileResponse:
    conflict = db.query(User).filter(User.email == payload.email, User.id != current_user.id).first()
    if conflict is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )
    current_user.full_name = payload.full_name
    current_user.email = payload.email
    db.commit()
    db.refresh(current_user)
    return UserProfileResponse.model_validate(current_user)


@router.post(
    "/change-password",
    response_model=ChangePasswordResponse,
    dependencies=[Depends(rate_limit_dependency("auth", 30))],
    summary="Verify current password, update bcrypt hash, and revoke existing sessions",
)
def change_password(
    payload: ChangePasswordRequest,
    auth_ctx: tuple[User, dict] = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> ChangePasswordResponse:
    user, claims = auth_ctx
    if not verify_password(payload.current_password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )
    if payload.new_password != payload.confirm_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password and confirm password do not match.",
        )
    if payload.new_password == payload.current_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must be different from your current password.",
        )
    try:
        user.password_hash = hash_password(payload.new_password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    user.token_version = int(getattr(user, "token_version", 0) or 0) + 1
    jti = str(claims["jti"])
    if db.get(RevokedToken, jti) is None:
        exp_ts = int(claims.get("exp", 0))
        exp_dt = datetime.fromtimestamp(exp_ts, tz=timezone.utc) if exp_ts else datetime.now(timezone.utc)
        db.add(RevokedToken(jti=jti, user_id=user.id, expires_at=exp_dt))
    db.commit()

    return ChangePasswordResponse(
        status="password_changed",
        sessions_revoked=True,
        detail="Password changed successfully. Existing sessions have been revoked; please sign in again.",
    )


@router.post(
    "/sse-ticket",
    response_model=SSETicketResponse,
    summary="Issue a short-lived job-scoped ticket for SSE streaming",
)
def issue_sse_ticket(
    payload: SSETicketRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SSETicketResponse:
    job = db.get(BackgroundJob, payload.job_id)
    if job is None or job.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Background job not found.")
    ticket, ttl = create_sse_ticket(user_id=current_user.id, email=current_user.email, job_id=job.id, ttl_seconds=60)
    return SSETicketResponse(ticket=ticket, expires_in_seconds=ttl)
