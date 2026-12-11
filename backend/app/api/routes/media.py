"""Compliant YouTube lecture import, transcript fallback (.SRT/.VTT/paste), and Whisper audio/video transcription APIs."""

from __future__ import annotations

from pathlib import Path
import re
import uuid
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy.orm import Session

from app.agents.graph import invoke_studymate_workflow
from app.api.deps import (
    get_checkpoint_db_path,
    get_session_factory,
    get_upload_root,
    get_vector_store,
    get_vector_store_factory,
)
from app.core.config import get_settings
from app.core.rate_limit import rate_limit_dependency
from app.core.security import get_current_user
from app.db.models import Subject, Syllabus, User
from app.db.session import get_db
from app.schemas.contracts import (
    DocumentUploadAcceptedResponse,
    TranscriptFallbackImportRequest,
    YouTubeImportRequest,
    YouTubePreviewRequest,
    YouTubePreviewResponse,
    YouTubeTrackOut,
)
from app.services.file_validator import FileValidationError, MEDIA_EXTENSIONS, validate_media_file
from app.services.job_manager import get_job_manager
from app.services.text_chunker import ExtractedUnit
from app.services.youtube_service import (
    create_transcript_document,
    fetch_and_prepare_youtube_lecture,
    group_segments_into_units,
    parse_srt_or_vtt_segments,
    preview_youtube_lecture,
)

router = APIRouter(prefix="/materials", tags=["multimodal_materials"])
_SAFE_MEDIA_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _validate_ownership(db: Session, user_id: str, subject_id: str | None, syllabus_id: str | None) -> None:
    if subject_id:
        subj = db.get(Subject, subject_id)
        if subj is None or subj.user_id != user_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target subject not found.")
    if syllabus_id:
        syl = db.get(Syllabus, syllabus_id)
        if syl is None or syl.user_id != user_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target syllabus not found.")


@router.post(
    "/youtube/preview",
    response_model=YouTubePreviewResponse,
    dependencies=[Depends(rate_limit_dependency("default", 60))],
    summary="Preview public YouTube lecture metadata and permitted caption availability without downloading video",
)
def preview_youtube(
    payload: YouTubePreviewRequest,
    _current_user: User = Depends(get_current_user),
) -> YouTubePreviewResponse:
    try:
        res = preview_youtube_lecture(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return YouTubePreviewResponse(
        video_id=res.video_id,
        canonical_url=res.canonical_url,
        title=res.title,
        author_name=res.author_name,
        thumbnail_url=res.thumbnail_url,
        captions_available=res.captions_available,
        available_languages=[
            YouTubeTrackOut(
                language_code=t.language_code,
                language_name=t.language_name,
                is_generated=t.is_generated,
            )
            for t in res.available_languages
        ],
        fallback_required=res.fallback_required,
        fallback_reason=res.fallback_reason,
    )


@router.post(
    "/youtube/import",
    response_model=DocumentUploadAcceptedResponse,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 40))],
    summary="Import accessible permitted YouTube lecture captions with timestamp preservation and 5-agent workflow",
)
def import_youtube_lecture(
    payload: YouTubeImportRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentUploadAcceptedResponse:
    _validate_ownership(db, current_user.id, payload.subject_id, payload.syllabus_id)
    storage_dir = get_upload_root(request) / current_user.id / "transcripts"
    try:
        doc, _ = fetch_and_prepare_youtube_lecture(
            db=db,
            user_id=current_user.id,
            url=payload.url,
            subject_id=payload.subject_id,
            language_code=payload.language_code,
            storage_dir=storage_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    thread_id = f"yt_{uuid.uuid4().hex[:14]}"
    initial_state = {
        "user_id": current_user.id,
        "thread_id": thread_id,
        "workflow_type": "ingestion",
        "document_id": doc.id,
        "subject_id": payload.subject_id,
        "syllabus_id": payload.syllabus_id,
        "daily_hours": payload.daily_hours,
        "hop_count": 0,
        "max_hops": 10,
        "agent_trace": [],
        "inter_agent_messages": [],
    }
    ckpt_path = get_checkpoint_db_path(request)
    if payload.background:
        job = get_job_manager().submit_ingestion_job(
            db=db,
            user_id=current_user.id,
            initial_state=initial_state,
            thread_id=thread_id,
            session_factory=get_session_factory(request),
            vector_store_factory=get_vector_store_factory(request),
            checkpoint_db_path=ckpt_path,
        )
        return DocumentUploadAcceptedResponse(
            mode="background",
            job_id=job.id,
            thread_id=thread_id,
            status=job.status,
            document_id=doc.id,
        )

    res = invoke_studymate_workflow(
        initial_state=initial_state,
        thread_id=thread_id,
        db=db,
        vector_store=get_vector_store(request),
        checkpoint_db_path=ckpt_path,
    )
    st = res["state"]
    return DocumentUploadAcceptedResponse(
        mode="sync",
        thread_id=thread_id,
        status="waiting_hitl" if res["interrupted"] else "completed",
        interrupted=res["interrupted"],
        next_nodes=res["next_nodes"],
        document_id=st.get("document_id", doc.id),
        duplicate_result=st.get("duplicate_result") or {},
        agent_trace=st.get("agent_trace") or [],
    )


@router.post(
    "/transcript/import",
    response_model=DocumentUploadAcceptedResponse,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 40))],
    summary="Import user-provided or .SRT/.VTT fallback lecture transcript with 5-agent workflow",
)
def import_transcript_text(
    payload: TranscriptFallbackImportRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentUploadAcceptedResponse:
    _validate_ownership(db, current_user.id, payload.subject_id, payload.syllabus_id)
    raw = payload.raw_text.strip()
    segs = parse_srt_or_vtt_segments(raw)
    if segs:
        units = group_segments_into_units(segs, source_modality="transcript_spoken")
    else:
        units = [
            ExtractedUnit(
                text=raw,
                ref_label="Transcript Sec. 1",
                section_title=payload.title[:80],
                source_modality="transcript_spoken",
            )
        ]

    if not units:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No usable text found in transcript.")

    storage_dir = get_upload_root(request) / current_user.id / "transcripts"
    doc = create_transcript_document(
        db=db,
        user_id=current_user.id,
        subject_id=payload.subject_id,
        title=payload.title.strip(),
        doc_format="transcript",
        units=units,
        source_url=payload.source_url,
        transcript_language=payload.language_code,
        transcript_source="srt_vtt_upload" if segs else "user_transcript",
        storage_dir=storage_dir,
    )

    thread_id = f"tr_{uuid.uuid4().hex[:14]}"
    initial_state = {
        "user_id": current_user.id,
        "thread_id": thread_id,
        "workflow_type": "ingestion",
        "document_id": doc.id,
        "subject_id": payload.subject_id,
        "syllabus_id": payload.syllabus_id,
        "daily_hours": payload.daily_hours,
        "hop_count": 0,
        "max_hops": 10,
        "agent_trace": [],
        "inter_agent_messages": [],
    }
    ckpt_path = get_checkpoint_db_path(request)
    if payload.background:
        job = get_job_manager().submit_ingestion_job(
            db=db,
            user_id=current_user.id,
            initial_state=initial_state,
            thread_id=thread_id,
            session_factory=get_session_factory(request),
            vector_store_factory=get_vector_store_factory(request),
            checkpoint_db_path=ckpt_path,
        )
        return DocumentUploadAcceptedResponse(
            mode="background", job_id=job.id, thread_id=thread_id, status=job.status, document_id=doc.id
        )

    res = invoke_studymate_workflow(
        initial_state=initial_state,
        thread_id=thread_id,
        db=db,
        vector_store=get_vector_store(request),
        checkpoint_db_path=ckpt_path,
    )
    st = res["state"]
    return DocumentUploadAcceptedResponse(
        mode="sync",
        thread_id=thread_id,
        status="waiting_hitl" if res["interrupted"] else "completed",
        interrupted=res["interrupted"],
        next_nodes=res["next_nodes"],
        document_id=st.get("document_id", doc.id),
        duplicate_result=st.get("duplicate_result") or {},
        agent_trace=st.get("agent_trace") or [],
    )


@router.post(
    "/transcript/upload-caption-file",
    response_model=DocumentUploadAcceptedResponse,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 40))],
    summary="Upload an authorized .SRT or .VTT caption file directly",
)
async def upload_caption_file(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    subject_id: str | None = Form(default=None),
    syllabus_id: str | None = Form(default=None),
    source_url: str | None = Form(default=None),
    language_code: str = Form(default="en"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentUploadAcceptedResponse:
    raw_bytes = await file.read(10 * 1024 * 1024)
    if not raw_bytes or b"\x00" in raw_bytes[:2048]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or empty subtitle file.")
    text = raw_bytes.decode("utf-8", errors="replace")
    clean_title = (title or "").strip() or (Path(file.filename or "captions.srt").stem)
    return import_transcript_text(
        payload=TranscriptFallbackImportRequest(
            title=clean_title,
            raw_text=text,
            subject_id=subject_id,
            syllabus_id=syllabus_id,
            source_url=source_url,
            language_code=language_code,
            background=False,
        ),
        request=request,
        current_user=current_user,
        db=db,
    )


@router.post(
    "/media/upload",
    response_model=DocumentUploadAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 20))],
    summary="Upload authorized lecture audio/video for local CPU INT8 Whisper transcription and optional slide OCR",
)
async def upload_media_lecture(
    request: Request,
    file: UploadFile = File(...),
    subject_id: str | None = Form(default=None),
    syllabus_id: str | None = Form(default=None),
    model_size: str = Form(default="base"),
    language: str = Form(default="auto"),
    extract_video_slides: bool = Form(default=False),
    daily_hours: float = Form(default=2.0, ge=0.5, le=16.0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentUploadAcceptedResponse:
    if model_size.lower() not in {"base", "small"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="model_size must be 'base' or 'small'.")
    _validate_ownership(db, current_user.id, subject_id, syllabus_id)
    db.rollback()

    raw_name = Path(file.filename or "lecture.mp3").name
    safe_name = _SAFE_MEDIA_NAME_RE.sub("_", raw_name).strip("._") or "lecture.mp3"
    ext = Path(safe_name).suffix.lower()
    if ext not in MEDIA_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported media format '{ext}'. Allowed: {sorted(MEDIA_EXTENSIONS)}",
        )

    settings = get_settings()
    max_bytes = settings.max_media_upload_mb * 1024 * 1024
    dest_dir = get_upload_root(request) / current_user.id / "media"
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved_path = dest_dir / f"{uuid.uuid4()}_{safe_name}"

    total_written = 0
    try:
        with saved_path.open("wb") as out_fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Media file exceeds maximum limit of {settings.max_media_upload_mb} MB.",
                    )
                out_fh.write(chunk)
        vinfo = validate_media_file(saved_path, original_filename=raw_name)
    except HTTPException:
        saved_path.unlink(missing_ok=True)
        raise
    except FileValidationError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    transcript_backup_dir = get_upload_root(request) / current_user.id / "transcripts"
    job = get_job_manager().submit_transcription_job(
        db=db,
        user_id=current_user.id,
        media_path=str(saved_path),
        original_filename=raw_name,
        doc_format=vinfo.doc_format,
        subject_id=subject_id,
        syllabus_id=syllabus_id,
        model_size=model_size.lower(),
        language=language,
        extract_video_slides=bool(extract_video_slides),
        daily_hours=daily_hours,
        session_factory=get_session_factory(request),
        vector_store_factory=get_vector_store_factory(request),
        checkpoint_db_path=get_checkpoint_db_path(request),
        storage_dir=str(transcript_backup_dir),
    )
    return DocumentUploadAcceptedResponse(
        mode="background",
        job_id=job.id,
        thread_id=job.thread_id,
        status=job.status,
    )
