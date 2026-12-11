"""Application configuration and environment path enforcement."""

import os
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Centralized settings loaded from .env with D:/E: storage defaults."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI-Powered StudyMate"
    app_env: str = "development"
    api_prefix: str = "/api/v1"
    secret_key: str = "studymate-local-dev-secret-replace-before-prod-2026"
    access_token_expire_minutes: int = 60

    # Local storage on E:\ (workspace)
    data_root: Path = PROJECT_ROOT / "data"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    sqlite_db_path: Path = PROJECT_ROOT / "data" / "studymate.db"
    chroma_persist_dir: Path = PROJECT_ROOT / "data" / "chroma"
    database_url: str | None = None

    # ML datasets, caches & checkpoints on D:\
    ml_data_root: Path = Path("D:/StudyMateData")
    ml_cache_root: Path = Path("D:/StudyMateCache")
    hf_home: Path = Path("D:/StudyMateCache/huggingface")
    torch_home: Path = Path("D:/StudyMateCache/torch")
    pip_cache_dir: Path = Path("D:/StudyMateCache/pip")
    temp_dir: Path = Path("D:/StudyMateCache/temp")

    # OCR
    tesseract_cmd: Path = Path("D:/Tools/Tesseract-OCR/tesseract.exe")

    # Compute policy
    device_preference: str = "auto"
    cpu_threads: int = 8
    max_upload_mb: int = 50
    max_media_upload_mb: int = 200
    max_media_duration_minutes: int = 120

    def effective_database_url(self) -> str:
        """Return configured DATABASE_URL or default local SQLite file URL."""
        if self.database_url:
            return self.database_url
        db_path = self.sqlite_db_path.resolve().as_posix()
        return f"sqlite:///{db_path}"

    def ensure_directories_and_env(self) -> None:
        """Create workspace data directories and bind ML caches away from C:\\."""
        for p in (
            self.data_root,
            self.upload_dir,
            self.sqlite_db_path.parent,
            self.chroma_persist_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)

        os.environ.setdefault("HF_HOME", str(self.hf_home))
        os.environ.setdefault("TORCH_HOME", str(self.torch_home))
        os.environ.setdefault("PIP_CACHE_DIR", str(self.pip_cache_dir))
        if self.temp_dir.exists():
            os.environ["TEMP"] = str(self.temp_dir)
            os.environ["TMP"] = str(self.temp_dir)


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance and ensure local folders exist."""
    settings = Settings()
    settings.ensure_directories_and_env()
    return settings
