"""Secure file validation: magic bytes, ZIP-bomb protection, size limits, and SHA-256 hashing."""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

from app.core.config import get_settings


class FileValidationError(ValueError):
    """Raised when an uploaded file fails security, corruption, or format checks."""


@dataclass(frozen=True)
class ValidatedFileInfo:
    doc_format: str  # pdf | pptx | docx | txt | image
    mime_type: str
    sha256_hash: str
    size_bytes: int


ALLOWED_EXTENSIONS = {
    ".pdf": "pdf",
    ".pptx": "pptx",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "txt",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".bmp": "image",
    ".tif": "image",
    ".tiff": "image",
    ".webp": "image",
    ".srt": "transcript",
    ".vtt": "transcript",
}

MEDIA_EXTENSIONS = {
    ".mp3": "audio",
    ".wav": "audio",
    ".m4a": "audio",
    ".ogg": "audio",
    ".flac": "audio",
    ".aac": "audio",
    ".mp4": "video",
    ".mkv": "video",
    ".webm": "video",
    ".mov": "video",
    ".avi": "video",
}

FORMAT_MIME = {
    "pdf": "application/pdf",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain",
    "image": "image/raster",
    "transcript": "text/plain",
    "audio": "audio/mpeg",
    "video": "video/mp4",
}

MAX_ZIP_UNCOMPRESSED_BYTES = 250 * 1024 * 1024  # 250 MB ZIP-bomb cap
MAX_ZIP_RATIO = 100.0


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_document_file(path: Path, original_filename: str | None = None) -> ValidatedFileInfo:
    """Validate file existence, size, magic bytes, and Office ZIP integrity."""
    if not path.exists() or not path.is_file():
        raise FileValidationError(f"File does not exist: {path}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise FileValidationError("Uploaded file is empty (0 bytes).")

    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise FileValidationError(f"File exceeds maximum size limit ({get_settings().max_upload_mb} MB).")

    ext = Path(original_filename or path.name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise FileValidationError(f"Unsupported file extension: '{ext}'.")
    doc_format = ALLOWED_EXTENSIONS[ext]

    header = path.read_bytes()[:16]

    if doc_format == "pdf":
        if not header.startswith(b"%PDF-"):
            raise FileValidationError("Corrupted or invalid PDF: missing %PDF- magic header.")
    elif doc_format in {"pptx", "docx"}:
        if not header.startswith(b"PK\x03\x04"):
            raise FileValidationError(f"Corrupted or invalid {doc_format.upper()}: missing ZIP magic header.")
        try:
            with zipfile.ZipFile(path, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise FileValidationError(f"Corrupted ZIP entry '{bad}' in {doc_format.upper()}.")
                infos = zf.infolist()
                total_uncompressed = sum(i.file_size for i in infos)
                if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise FileValidationError("Archive exceeds uncompressed size safety limit (ZIP-bomb guard).")
                if size_bytes > 0 and (total_uncompressed / size_bytes) > MAX_ZIP_RATIO:
                    raise FileValidationError("Suspicious compression ratio detected (ZIP-bomb guard).")
                names = set(zf.namelist())
                required_prefix = "ppt/" if doc_format == "pptx" else "word/"
                if not any(n.startswith(required_prefix) for n in names):
                    raise FileValidationError(f"Invalid {doc_format.upper()} archive: missing '{required_prefix}' content.")
        except zipfile.BadZipFile as exc:
            raise FileValidationError(f"Corrupted {doc_format.upper()} archive: {exc}") from exc
    elif doc_format == "image":
        valid_img = (
            header.startswith(b"\x89PNG\r\n\x1a\n")
            or header.startswith(b"\xff\xd8\xff")
            or header.startswith(b"BM")
            or header.startswith(b"II*\x00")
            or header.startswith(b"MM\x00*")
            or (header.startswith(b"RIFF") and header[8:12] == b"WEBP")
        )
        if not valid_img:
            raise FileValidationError("Corrupted or unrecognized image magic bytes.")
    elif doc_format in {"txt", "transcript"}:
        # Reject binary blobs disguised as .txt/.srt/.vtt
        sample = path.read_bytes()[:4096]
        if b"\x00" in sample:
            raise FileValidationError("Invalid text/caption file: null bytes detected.")

    return ValidatedFileInfo(
        doc_format=doc_format,
        mime_type=FORMAT_MIME[doc_format],
        sha256_hash=compute_sha256(path),
        size_bytes=size_bytes,
    )


def validate_media_file(path: Path, original_filename: str | None = None) -> ValidatedFileInfo:
    """Validate uploaded audio/video lecture file size, extension, and header bytes cleanly."""
    if not path.exists() or not path.is_file():
        raise FileValidationError(f"Media file does not exist: {path}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise FileValidationError("Uploaded media file is empty (0 bytes).")

    settings = get_settings()
    max_bytes = settings.max_media_upload_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise FileValidationError(
            f"Media file exceeds maximum size limit ({settings.max_media_upload_mb} MB)."
        )

    ext = Path(original_filename or path.name).suffix.lower()
    if ext not in MEDIA_EXTENSIONS:
        raise FileValidationError(f"Unsupported media extension '{ext}'.")
    doc_format = MEDIA_EXTENSIONS[ext]

    header = path.read_bytes()[:32]
    if ext == ".wav" and not (header.startswith(b"RIFF") and header[8:12] == b"WAVE"):
        raise FileValidationError("Corrupted or invalid WAV audio header.")
    if ext == ".flac" and not header.startswith(b"fLaC"):
        raise FileValidationError("Corrupted or invalid FLAC audio header.")
    if ext == ".ogg" and not header.startswith(b"OggS"):
        raise FileValidationError("Corrupted or invalid OGG audio header.")
    if ext in {".mp4", ".m4a", ".mov"} and b"ftyp" not in header:
        raise FileValidationError("Corrupted or unrecognized MP4/M4A container header.")
    if ext in {".webm", ".mkv"} and not header.startswith(b"\x1a\x45\xdf\xa3"):
        raise FileValidationError("Corrupted or unrecognized MKV/WebM container header.")

    mime_override = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".aac": "audio/aac",
        ".mp4": "video/mp4",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
    }
    return ValidatedFileInfo(
        doc_format=doc_format,
        mime_type=mime_override.get(ext, FORMAT_MIME[doc_format]),
        sha256_hash=compute_sha256(path),
        size_bytes=size_bytes,
    )
