"""FastAPI application entrypoint, Swagger configuration, and Phase 7 router assembly."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import auth, documents, media, planner, progress, quizzes, rag, revision, subjects
from app.core.config import get_settings
from app.db.chroma_client import COLLECTION_NAME, StudyMateVectorStore
from app.db.session import check_sqlite_wal, init_db
from app.schemas.contracts import HealthResponse


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    init_db()
    from app.services.job_manager import get_job_manager

    get_job_manager().recover_stale_jobs()
    StudyMateVectorStore(settings.chroma_persist_dir)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        description=(
            "AI-Powered StudyMate REST API: JWT Auth, Multi-Format Hybrid OCR Ingestion, "
            "Duplicate Confirmation HITL, Dynamic Syllabus Mapping, Grounded RAG, Adaptive "
            "Planning & Quizzes, Progress Tracking, and LangGraph Multi-Agent Orchestration."
        ),
        version="0.7.0-phase7",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        s = get_settings()
        journal = check_sqlite_wal() if s.effective_database_url().startswith("sqlite") else "n/a"
        tess_exists = s.tesseract_cmd.exists()
        return HealthResponse(
            status="ok",
            app_name=s.app_name,
            database_backend="sqlite" if s.effective_database_url().startswith("sqlite") else "postgresql",
            sqlite_journal_mode=journal,
            chroma_collection=COLLECTION_NAME,
            tesseract_configured=bool(s.tesseract_cmd),
            tesseract_available=tess_exists,
            ml_data_root=str(s.ml_data_root),
            ml_cache_root=str(s.ml_cache_root),
        )

    prefix = settings.api_prefix
    app.include_router(auth.router, prefix=prefix)
    app.include_router(subjects.router, prefix=prefix)
    app.include_router(documents.router, prefix=prefix)
    app.include_router(media.router, prefix=prefix)
    app.include_router(rag.router, prefix=prefix)
    app.include_router(planner.router, prefix=prefix)
    app.include_router(quizzes.router, prefix=prefix)
    app.include_router(revision.router, prefix=prefix)
    app.include_router(progress.router, prefix=prefix)

    return app


app = create_app()
