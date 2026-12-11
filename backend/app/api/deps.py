"""Shared FastAPI route dependencies for DB factories, vector store, uploads, and safe filenames."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Callable
from fastapi import HTTPException, Request, UploadFile, status
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.db.chroma_client import StudyMateVectorStore
from app.db.session import SessionLocal
from app.services.file_validator import ALLOWED_EXTENSIONS, FileValidationError, validate_document_file

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def get_session_factory(request: Request) -> sessionmaker:
    return getattr(request.app.state, "session_factory", SessionLocal)


def get_vector_store(request: Request) -> StudyMateVectorStore:
    vs = getattr(request.app.state, "vector_store", None)
    return vs if vs is not None else StudyMateVectorStore()


def get_vector_store_factory(request: Request) -> Callable[[], StudyMateVectorStore]:
    vs = getattr(request.app.state, "vector_store", None)
    return (lambda: vs) if vs is not None else StudyMateVectorStore


def get_checkpoint_db_path(request: Request) -> str | None:
    return getattr(request.app.state, "checkpoint_db_path", None)


def get_upload_root(request: Request) -> Path:
    root = getattr(request.app.state, "upload_dir", None)
    path = Path(root) if root is not None else get_settings().upload_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


async def save_validated_upload(
    upload: UploadFile,
    dest_dir: Path,
    file_id: str,
) -> tuple[Path, str]:
    """Read, size-check, validate magic bytes, and safely persist an uploaded file."""
    raw_name = Path(upload.filename or "upload.txt").name
    safe_name = _SAFE_NAME_RE.sub("_", raw_name).strip("._") or "upload.txt"
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    settings = get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    content = await upload.read(max_bytes + 1)
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    saved_path = dest_dir / f"{file_id}_{safe_name}"
    saved_path.write_bytes(content)

    try:
        validate_document_file(saved_path)
    except FileValidationError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return saved_path, raw_name
