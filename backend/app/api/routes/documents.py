"""Document upload (background/sync 5-agent OCR workflow), listing, and duplicate HITL resume APIs."""

from __future__ import annotations

import json
from pathlib import Path
import uuid
from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.agents.graph import invoke_studymate_workflow, resume_studymate_workflow
from app.api.deps import (
    get_checkpoint_db_path,
    get_session_factory,
    get_upload_root,
    get_vector_store,
    get_vector_store_factory,
    save_validated_upload,
)
from app.core.rate_limit import rate_limit_dependency
from app.core.security import get_current_user
from app.db.models import BackgroundJob, Document, DocumentChunk, DuplicateGroup, Subject, Syllabus, User
from app.db.session import get_db
from app.schemas.contracts import (
    DocumentDeleteResponse,
    DocumentExtractedTextPatchRequest,
    DocumentExtractedTextResponse,
    DocumentPatchRequest,
    DocumentResponse,
    DocumentUploadAcceptedResponse,
    DuplicateDecisionRequest,
    ExtractedPageBlock,
    PendingDuplicateOut,
)
from app.services.embedding_service import build_chunk_ref_label
from app.services.job_manager import get_job_manager

router = APIRouter(prefix="/documents", tags=["documents"])


def _doc_to_response(db: Session, doc: Document) -> DocumentResponse:
    c_cnt = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).count()
    dup = (
        db.query(DuplicateGroup)
        .filter(DuplicateGroup.duplicate_doc_id == doc.id)
        .order_by(DuplicateGroup.created_at.desc())
        .first()
    )
    return DocumentResponse(
        id=doc.id,
        subject_id=doc.subject_id,
        original_filename=doc.original_filename,
        doc_format=doc.doc_format,
        material_type=doc.material_type,
        material_type_confidence=float(doc.classification_confidence or 0.0),
        status=doc.status,
        is_duplicate=dup is not None,
        duplicate_of_doc_id=dup.primary_doc_id if dup is not None else None,
        chunk_count=c_cnt,
        ocr_used=bool(doc.ocr_used),
        ocr_avg_confidence=doc.ocr_avg_confidence,
        source_url=getattr(doc, "source_url", None),
        external_id=getattr(doc, "external_id", None),
        media_duration_sec=getattr(doc, "media_duration_sec", None),
        transcript_language=getattr(doc, "transcript_language", None),
        transcript_source=getattr(doc, "transcript_source", None),
        created_at=doc.created_at,
    )


@router.post(
    "/upload",
    response_model=DocumentUploadAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 40))],
    summary="Upload study material for OCR extraction, classification, duplicate check, mapping, and planning",
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    subject_id: str | None = Form(default=None),
    syllabus_id: str | None = Form(default=None),
    prefer_handwritten: bool = Form(default=False),
    ocr_mode: str = Form(default="fast"),
    page_start: int | None = Form(default=None, ge=1),
    page_end: int | None = Form(default=None, ge=1),
    auto_generate_quiz: bool = Form(default=False),
    daily_hours: float = Form(default=2.0, ge=0.5, le=16.0),
    background: bool = Form(default=True),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentUploadAcceptedResponse:
    if page_start is not None and page_end is not None and page_start > page_end:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="page_start must be <= page_end.")
    if subject_id:
        subj = db.get(Subject, subject_id)
        if subj is None or subj.user_id != current_user.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target subject not found.")
    if syllabus_id:
        syl = db.get(Syllabus, syllabus_id)
        if syl is None or syl.user_id != current_user.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target syllabus not found.")

    # Release any DEFERRED SQLite read snapshot before async file I/O & background job insert
    db.rollback()

    dest_dir = get_upload_root(request) / current_user.id
    saved_path, orig_name = await save_validated_upload(file, dest_dir, str(uuid.uuid4()))

    thread_id = f"ingest_{uuid.uuid4().hex[:14]}"
    initial_state = {
        "user_id": current_user.id,
        "thread_id": thread_id,
        "workflow_type": "ingestion",
        "file_path": str(saved_path),
        "original_filename": orig_name,
        "subject_id": subject_id,
        "syllabus_id": syllabus_id,
        "prefer_handwritten": prefer_handwritten,
        "ocr_mode": "accurate" if ocr_mode.strip().lower() == "accurate" else "fast",
        "page_start": page_start,
        "page_end": page_end,
        "auto_generate_quiz": auto_generate_quiz,
        "daily_hours": daily_hours,
        "hop_count": 0,
        "max_hops": 10,
        "agent_trace": [],
        "inter_agent_messages": [],
    }
    ckpt_path = get_checkpoint_db_path(request)

    if background:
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
        )

    res = invoke_studymate_workflow(
        initial_state=initial_state,
        thread_id=thread_id,
        db=db,
        vector_store=get_vector_store(request),
        checkpoint_db_path=ckpt_path,
    )
    st = res["state"]
    if st.get("error_message") and not st.get("document_id"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=st["error_message"])
    return DocumentUploadAcceptedResponse(
        mode="sync",
        thread_id=thread_id,
        status="waiting_hitl" if res["interrupted"] else "completed",
        interrupted=res["interrupted"],
        next_nodes=res["next_nodes"],
        document_id=st.get("document_id"),
        duplicate_result=st.get("duplicate_result") or {},
        agent_trace=st.get("agent_trace") or [],
    )


@router.get("", response_model=list[DocumentResponse], summary="List uploaded documents for authenticated user")
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DocumentResponse]:
    docs = (
        db.query(Document)
        .filter(Document.user_id == current_user.id)
        .order_by(Document.created_at.desc())
        .all()
    )
    return [_doc_to_response(db, d) for d in docs]


@router.get(
    "/duplicates/pending",
    response_model=list[PendingDuplicateOut],
    summary="List unresolved HITL duplicate groups for authenticated user",
)
def list_pending_duplicates(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[PendingDuplicateOut]:
    groups = (
        db.query(DuplicateGroup)
        .filter(DuplicateGroup.user_id == current_user.id, DuplicateGroup.resolution == "pending")
        .order_by(DuplicateGroup.created_at.desc())
        .all()
    )
    jobs = (
        db.query(BackgroundJob)
        .filter(BackgroundJob.user_id == current_user.id, BackgroundJob.status == "waiting_hitl")
        .all()
    )
    out: list[PendingDuplicateOut] = []
    for g in groups:
        dup_doc = db.get(Document, g.duplicate_doc_id)
        prim_doc = db.get(Document, g.primary_doc_id)
        if dup_doc is None or prim_doc is None:
            continue
        matched_thread = next(
            (j.thread_id for j in jobs if j.result_json and g.duplicate_doc_id in j.result_json),
            None,
        )
        out.append(
            PendingDuplicateOut(
                duplicate_doc_id=g.duplicate_doc_id,
                duplicate_filename=dup_doc.original_filename,
                primary_doc_id=g.primary_doc_id,
                primary_filename=prim_doc.original_filename,
                dup_type=g.dup_type,
                similarity_score=round(float(g.similarity_score), 4),
                thread_id=matched_thread,
                created_at=g.created_at,
            )
        )
    return out


@router.get("/{doc_id}", response_model=DocumentResponse, summary="Inspect a user-owned document")
def get_document(
    doc_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    doc = db.get(Document, doc_id)
    if doc is None or doc.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return _doc_to_response(db, doc)


@router.post(
    "/{doc_id}/duplicate-decision",
    response_model=DocumentUploadAcceptedResponse,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 40))],
    summary="Resolve HITL duplicate confirmation (keep, merge, or discard) and resume LangGraph thread",
)
def resolve_duplicate_decision(
    doc_id: str,
    payload: DuplicateDecisionRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentUploadAcceptedResponse:
    doc = db.get(Document, doc_id)
    if doc is None or doc.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    thread_id = payload.thread_id
    if not thread_id:
        # Look up matching waiting_hitl or recent ingestion BackgroundJob referencing doc_id
        from app.db.models import BackgroundJob

        jobs = (
            db.query(BackgroundJob)
            .filter(BackgroundJob.user_id == current_user.id, BackgroundJob.job_type == "ingestion")
            .order_by(BackgroundJob.created_at.desc())
            .all()
        )
        for j in jobs:
            if j.result_json and doc_id in j.result_json:
                thread_id = j.thread_id
                break

    if thread_id:
        res = resume_studymate_workflow(
            thread_id=thread_id,
            decision=payload.decision,
            db=db,
            vector_store=get_vector_store(request),
            checkpoint_db_path=get_checkpoint_db_path(request),
        )
        st = res["state"]
        summary = {
            "document_id": st.get("document_id", doc_id),
            "duplicate_result": st.get("duplicate_result") or {},
            "coverage_event": st.get("coverage_event"),
            "plan_updated": st.get("plan_updated", False),
            "agent_trace": st.get("agent_trace") or [],
        }
        get_job_manager().mark_thread_job_completed(db, current_user.id, thread_id, summary)
        return DocumentUploadAcceptedResponse(
            mode="sync",
            thread_id=thread_id,
            status="completed",
            interrupted=res["interrupted"],
            next_nodes=res["next_nodes"],
            document_id=st.get("document_id", doc_id),
            duplicate_result=st.get("duplicate_result") or {},
            agent_trace=st.get("agent_trace") or [],
        )

    # Direct fallback resolution if no LangGraph thread_id is associated
    db.query(DuplicateGroup).filter_by(user_id=current_user.id, duplicate_doc_id=doc_id).update(
        {"resolution": payload.decision}
    )
    if payload.decision == "discard":
        doc.status = "discarded"
    db.commit()
    return DocumentUploadAcceptedResponse(
        mode="sync",
        thread_id="direct",
        status="completed",
        interrupted=False,
        document_id=doc_id,
        duplicate_result={"user_decision": payload.decision},
        agent_trace=[],
    )


@router.post(
    "/upload-handwritten-batch",
    response_model=DocumentUploadAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 40))],
    summary="Upload one or more handwritten note photos / scanned PDFs into one page-tracked document",
)
async def upload_handwritten_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    title: str | None = Form(default=None),
    subject_id: str | None = Form(default=None),
    syllabus_id: str | None = Form(default=None),
    ocr_mode: str = Form(default="fast"),
    page_start: int | None = Form(default=None, ge=1),
    page_end: int | None = Form(default=None, ge=1),
    daily_hours: float = Form(default=2.0, ge=0.5, le=16.0),
    background: bool = Form(default=True),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentUploadAcceptedResponse:
    if page_start is not None and page_end is not None and page_start > page_end:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="page_start must be <= page_end.")
    if not files or len(files) > 25:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Upload between 1 and 25 handwritten note pages.")
    if subject_id:
        subj = db.get(Subject, subject_id)
        if subj is None or subj.user_id != current_user.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target subject not found.")
    if syllabus_id:
        syl = db.get(Syllabus, syllabus_id)
        if syl is None or syl.user_id != current_user.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target syllabus not found.")
    db.rollback()

    dest_dir = get_upload_root(request) / current_user.id
    saved_items: list[tuple[Path, str]] = []
    for f in files:
        sp, orig = await save_validated_upload(f, dest_dir, str(uuid.uuid4()))
        saved_items.append((sp, orig))

    if len(saved_items) == 1:
        target_path, target_name = saved_items[0]
        if title and title.strip():
            ext = Path(target_name).suffix or ".png"
            target_name = f"{title.strip()}{ext}"
    else:
        from app.services.doc_processor import bundle_images_to_pdf
        from app.services.file_validator import ALLOWED_EXTENSIONS

        for sp, orig in saved_items:
            if ALLOWED_EXTENSIONS.get(Path(orig).suffix.lower()) != "image":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Multi-file handwritten batch upload accepts image files (.png, .jpg, .jpeg, .bmp, .tif, .webp).",
                )
        bundle_id = str(uuid.uuid4())
        target_path = dest_dir / f"{bundle_id}_handwritten_notes.pdf"
        bundle_images_to_pdf([sp for sp, _ in saved_items], target_path)
        for sp, _ in saved_items:
            sp.unlink(missing_ok=True)
        clean_title = (title or "").strip() or f"Handwritten_Notes_{len(saved_items)}p"
        target_name = f"{clean_title}.pdf" if not clean_title.lower().endswith(".pdf") else clean_title

    thread_id = f"ingest_{uuid.uuid4().hex[:14]}"
    initial_state = {
        "user_id": current_user.id,
        "thread_id": thread_id,
        "workflow_type": "ingestion",
        "file_path": str(target_path),
        "original_filename": target_name,
        "subject_id": subject_id,
        "syllabus_id": syllabus_id,
        "prefer_handwritten": True,
        "ocr_mode": "accurate" if ocr_mode.strip().lower() == "accurate" else "fast",
        "page_start": page_start,
        "page_end": page_end,
        "auto_generate_quiz": False,
        "daily_hours": daily_hours,
        "hop_count": 0,
        "max_hops": 10,
        "agent_trace": [],
        "inter_agent_messages": [],
    }
    ckpt_path = get_checkpoint_db_path(request)
    if background:
        job = get_job_manager().submit_ingestion_job(
            db=db,
            user_id=current_user.id,
            initial_state=initial_state,
            thread_id=thread_id,
            session_factory=get_session_factory(request),
            vector_store_factory=get_vector_store_factory(request),
            checkpoint_db_path=ckpt_path,
        )
        return DocumentUploadAcceptedResponse(mode="background", job_id=job.id, thread_id=thread_id, status=job.status)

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
        document_id=st.get("document_id"),
        duplicate_result=st.get("duplicate_result") or {},
        agent_trace=st.get("agent_trace") or [],
    )


@router.get("/{doc_id}/pages/{page_number}/image", summary="Fetch original image or rendered PDF page PNG for OCR verification")
def get_document_page_image(
    doc_id: str,
    page_number: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    doc = db.get(Document, doc_id)
    if doc is None or doc.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    fpath = Path(doc.storage_path)
    if not fpath.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored file not found on disk.")

    if doc.doc_format == "image":
        import io
        from PIL import Image, ImageOps

        with Image.open(fpath) as im:
            n_frames = max(1, int(getattr(im, "n_frames", 1) or 1))
            if page_number < 1 or page_number > n_frames:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Page out of range.")
            if n_frames > 1:
                im.seek(page_number - 1)
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return Response(content=buf.getvalue(), media_type="image/png")

    if doc.doc_format == "pdf":
        import pymupdf

        pdf_doc = pymupdf.open(fpath)
        try:
            if page_number < 1 or page_number > len(pdf_doc):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDF page out of range.")
            pix = pdf_doc[page_number - 1].get_pixmap(dpi=150)
            return Response(content=pix.tobytes("png"), media_type="image/png")
        finally:
            pdf_doc.close()

    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Image preview is supported only for images and PDFs.")


@router.get("/{doc_id}/media", summary="Stream uploaded lecture audio or video for timestamped citation playback")
def get_document_media_file(
    doc_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    from fastapi.responses import FileResponse

    doc = db.get(Document, doc_id)
    if doc is None or doc.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    if doc.doc_format not in {"audio", "video"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Media streaming applies only to uploaded audio/video lectures.")
    fpath = Path(doc.storage_path)
    if not fpath.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media file not found on disk.")
    return FileResponse(path=fpath, media_type=doc.mime_type, filename=doc.original_filename)


@router.get("/{doc_id}/extracted-text", response_model=DocumentExtractedTextResponse, summary="Inspect extracted OCR or transcript text blocks")
def get_document_extracted_text(
    doc_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentExtractedTextResponse:
    doc = db.get(Document, doc_id)
    if doc is None or doc.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == doc.id, DocumentChunk.user_id == current_user.id)
        .order_by(DocumentChunk.chunk_index.asc())
        .all()
    )
    media_meta: dict = {}
    if doc.media_meta_json:
        try:
            media_meta = json.loads(doc.media_meta_json)
        except json.JSONDecodeError:
            media_meta = {}
    blocks = [
        ExtractedPageBlock(
            chunk_index=c.chunk_index,
            page_number=c.page_number,
            slide_number=c.slide_number,
            section_title=c.section_title,
            ref_label=build_chunk_ref_label(c, doc.doc_format),
            start_sec=c.start_sec,
            end_sec=c.end_sec,
            source_modality=getattr(c, "source_modality", "text") or "text",
            ocr_confidence=getattr(c, "ocr_confidence", None),
            text=c.text_content,
        )
        for c in chunks
    ]
    page_cnt = int(media_meta.get("page_or_slide_count") or max([c.page_number or 1 for c in chunks] or [1]))
    return DocumentExtractedTextResponse(
        document_id=doc.id,
        original_filename=doc.original_filename,
        doc_format=doc.doc_format,
        ocr_used=bool(doc.ocr_used),
        ocr_avg_confidence=doc.ocr_avg_confidence,
        page_count=page_cnt,
        has_image_preview=(doc.doc_format in {"image", "pdf"} and Path(doc.storage_path).exists()),
        source_url=getattr(doc, "source_url", None),
        media_duration_sec=getattr(doc, "media_duration_sec", None),
        transcript_language=getattr(doc, "transcript_language", None),
        transcript_source=getattr(doc, "transcript_source", None),
        media_meta=media_meta,
        blocks=blocks,
    )


@router.patch(
    "/{doc_id}/extracted-text",
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 20))],
    summary="Save user-corrected OCR or transcript text and safely reindex chunks in SQLite & ChromaDB",
)
def patch_document_extracted_text(
    doc_id: str,
    payload: DocumentExtractedTextPatchRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    from app.services.ingestion_pipeline import update_document_extracted_text_and_reindex

    try:
        return update_document_extracted_text_and_reindex(
            db=db,
            vector_store=get_vector_store(request),
            doc_id=doc_id,
            user_id=current_user.id,
            edited_units=[b.model_dump() for b in payload.blocks],
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


class _ReindexRequest(BaseModel):
    doc_ids: list[str] | None = None


@router.post(
    "/reindex",
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 10))],
    summary="Safely re-extract, re-chunk, and re-index authenticated user documents without re-uploading",
)
def reindex_documents_endpoint(
    request: Request,
    payload: _ReindexRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    from app.services.ingestion_pipeline import reindex_user_documents

    vstore = get_vector_store(request)
    return reindex_user_documents(
        db=db,
        vector_store=vstore,
        user_id=current_user.id,
        doc_ids=payload.doc_ids if payload else None,
    )


@router.patch(
    "/{doc_id}",
    response_model=DocumentResponse,
    summary="Rename an uploaded material or reassign it to another subject",
)
def patch_document_endpoint(
    doc_id: str,
    payload: DocumentPatchRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    from app.services.material_service import patch_user_document

    vstore = get_vector_store(request)
    try:
        doc = patch_user_document(
            db=db,
            vector_store=vstore,
            user_id=current_user.id,
            doc_id=doc_id,
            original_filename=payload.original_filename,
            subject_id=payload.subject_id,
            update_subject=payload.update_subject,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _doc_to_response(db, doc)


@router.post(
    "/{doc_id}/reprocess",
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 20))],
    summary="Reprocess and reindex a single material safely without re-uploading",
)
def reprocess_single_document(
    doc_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    from app.services.ingestion_pipeline import reindex_user_documents

    doc = db.get(Document, doc_id)
    if doc is None or doc.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    vstore = get_vector_store(request)
    return reindex_user_documents(db=db, vector_store=vstore, user_id=current_user.id, doc_ids=[doc_id])


@router.delete(
    "/{doc_id}",
    response_model=DocumentDeleteResponse,
    summary="Safely delete a material, cancel active jobs, purge vectors, and refresh coverage",
)
def delete_document_endpoint(
    doc_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentDeleteResponse:
    from app.services.material_service import delete_user_document

    vstore = get_vector_store(request)
    try:
        res = delete_user_document(db=db, vector_store=vstore, user_id=current_user.id, doc_id=doc_id)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DocumentDeleteResponse(**res)
