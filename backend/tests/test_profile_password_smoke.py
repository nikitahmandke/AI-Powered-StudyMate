"""Targeted smoke tests for Edit Profile (PATCH /auth/me) and Change Password (POST /auth/change-password)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.db.chroma_client import StudyMateVectorStore
from app.db.session import build_engine, get_db, init_db
from app.main import create_app


def _client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "profile_pw.db"
    eng = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(eng)
    sf = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)
    app = create_app()
    app.state.session_factory = sf
    app.state.vector_store = StudyMateVectorStore(persist_dir=tmp_path / "chroma")
    app.state.upload_dir = tmp_path / "uploads"
    app.state.checkpoint_db_path = str(tmp_path / "lg_ckpt.db")

    def _override():
        d = sf()
        try:
            yield d
        finally:
            d.close()

    app.dependency_overrides[get_db] = _override
    return TestClient(app)


def test_edit_profile_validation_duplicate_email_and_persistence(tmp_path: Path) -> None:
    client = _client(tmp_path)

    r1 = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "password": "Password123!", "full_name": "Alice Old"},
    )
    assert r1.status_code == 201
    tok1 = r1.json()["access_token"]
    h1 = {"Authorization": f"Bearer {tok1}"}

    r2 = client.post(
        "/api/v1/auth/register",
        json={"email": "bob@example.com", "password": "Password123!", "full_name": "Bob User"},
    )
    assert r2.status_code == 201

    # Duplicate email conflict
    dup = client.patch(
        "/api/v1/auth/me",
        headers=h1,
        json={"full_name": "Alice New", "email": "BOB@example.com"},
    )
    assert dup.status_code == 409

    # Validation error (blank name / invalid email)
    bad = client.patch(
        "/api/v1/auth/me",
        headers=h1,
        json={"full_name": "   ", "email": "not-an-email"},
    )
    assert bad.status_code == 422

    # Valid profile update + persistence across /me and re-login
    upd = client.patch(
        "/api/v1/auth/me",
        headers=h1,
        json={"full_name": "  Alice Updated  ", "email": "ALICE.NEW@example.com"},
    )
    assert upd.status_code == 200, upd.text
    assert upd.json()["full_name"] == "Alice Updated"
    assert upd.json()["email"] == "alice.new@example.com"

    me = client.get("/api/v1/auth/me", headers=h1)
    assert me.status_code == 200
    assert me.json()["full_name"] == "Alice Updated"
    assert me.json()["email"] == "alice.new@example.com"


def test_change_password_verification_and_all_session_revocation(tmp_path: Path) -> None:
    client = _client(tmp_path)

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "sec@example.com", "password": "OldPassword1!", "full_name": "Sec User"},
    )
    assert reg.status_code == 201
    token_tab1 = reg.json()["access_token"]

    # Second concurrent login session (tab 2)
    log2 = client.post(
        "/api/v1/auth/login",
        json={"email": "sec@example.com", "password": "OldPassword1!"},
    )
    assert log2.status_code == 200
    token_tab2 = log2.json()["access_token"]
    h_tab2 = {"Authorization": f"Bearer {token_tab2}"}

    # Wrong current password
    wrong_cur = client.post(
        "/api/v1/auth/change-password",
        headers=h_tab2,
        json={
            "current_password": "WrongPassword9!",
            "new_password": "NewPassword2!",
            "confirm_password": "NewPassword2!",
        },
    )
    assert wrong_cur.status_code == 400

    # Confirm mismatch
    mismatch = client.post(
        "/api/v1/auth/change-password",
        headers=h_tab2,
        json={
            "current_password": "OldPassword1!",
            "new_password": "NewPassword2!",
            "confirm_password": "DifferentPassword3!",
        },
    )
    assert mismatch.status_code == 400

    # Valid password change -> revokes ALL existing sessions
    ok = client.post(
        "/api/v1/auth/change-password",
        headers=h_tab2,
        json={
            "current_password": "OldPassword1!",
            "new_password": "NewPassword2!",
            "confirm_password": "NewPassword2!",
        },
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["sessions_revoked"] is True

    # Both tab1 and tab2 tokens must now fail with 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token_tab1}"}).status_code == 401
    assert client.get("/api/v1/auth/me", headers=h_tab2).status_code == 401

    # Old password rejected, new password succeeds & works on /me
    assert client.post("/api/v1/auth/login", json={"email": "sec@example.com", "password": "OldPassword1!"}).status_code == 401
    relogin = client.post("/api/v1/auth/login", json={"email": "sec@example.com", "password": "NewPassword2!"})
    assert relogin.status_code == 200
    new_tok = relogin.json()["access_token"]
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {new_tok}"}).status_code == 200
