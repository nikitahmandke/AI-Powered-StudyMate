"""Subject management, dynamic arbitrary-subject syllabus parsing, and coverage reporting routes."""

from __future__ import annotations

import json
import uuid
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_upload_root, get_vector_store, save_validated_upload
from app.core.rate_limit import rate_limit_dependency
from app.core.security import get_current_user
from app.db.models import Subject, Syllabus, SyllabusTopic, TopicMastery, User
from app.db.session import get_db
from app.schemas.contracts import (
    SubjectCreateRequest,
    SubjectDeleteResponse,
    SubjectImpactResponse,
    SubjectResponse,
    SubjectUpdateRequest,
    SupportingEvidenceRef,
    SyllabusCoverageResponse,
    SyllabusPreviewResponse,
    SyllabusTextUploadRequest,
    SyllabusTopicDetail,
    SyllabusTopicMergeRequest,
    SyllabusTopicUpdateRequest,
    SyllabusUnitGroup,
)
from app.services.material_service import (
    delete_subject_cascade,
    get_subject_deletion_impact,
    update_subject_metadata,
)
from app.services.syllabus_service import (
    create_syllabus_for_subject,
    delete_syllabus_topic,
    get_cached_coverage_report,
    map_syllabus_coverage,
    merge_syllabus_topics,
    preview_syllabus_for_subject,
    reparse_existing_syllabus,
    update_syllabus_topic,
)

router = APIRouter(prefix="/subjects", tags=["subjects"])


def _get_owned_subject(db: Session, user_id: str, subject_id: str) -> Subject:
    subj = db.get(Subject, subject_id)
    if subj is None or subj.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Subject not found.")
    return subj


def _build_coverage_response(db: Session, report) -> SyllabusCoverageResponse:
    rows = (
        db.query(SyllabusTopic, TopicMastery)
        .outerjoin(TopicMastery, TopicMastery.topic_id == SyllabusTopic.id)
        .filter(SyllabusTopic.syllabus_id == report.syllabus_id)
        .order_by(SyllabusTopic.unit_number.asc(), SyllabusTopic.order_index.asc(), SyllabusTopic.id.asc())
        .all()
    )

    topics_out: list[SyllabusTopicDetail] = []
    unit_buckets: dict[int, dict] = {}
    parent_ids = {top.parent_topic_id for top, _ in rows if top.parent_topic_id}

    for top, mast in rows:
        evs_raw: list[dict] = []
        if top.mapping_evidence_json:
            try:
                evs_raw = json.loads(top.mapping_evidence_json)
            except json.JSONDecodeError:
                evs_raw = []
        evs = [
            SupportingEvidenceRef(
                doc_id=str(e.get("doc_id", "")),
                filename=str(e.get("filename", "")),
                ref_label=str(e.get("ref_label", "")),
                score=float(e.get("score", 0.0)),
                doc_format=e.get("doc_format"),
                page_number=int(e["page_number"]) if e.get("page_number") is not None else None,
                source_url=e.get("source_url"),
                start_sec=float(e["start_sec"]) if e.get("start_sec") is not None else None,
            )
            for e in evs_raw
            if e.get("filename")
        ]
        detail = SyllabusTopicDetail(
            topic_id=top.id,
            parent_topic_id=top.parent_topic_id,
            node_level=top.node_level if top.node_level in {"topic", "subtopic"} else "topic",  # type: ignore[arg-type]
            order_index=int(top.order_index or 0),
            unit_number=top.unit_number,
            unit_title=top.unit_title,
            topic_title=top.topic_title,
            material_coverage_status=top.material_coverage_status,  # type: ignore[arg-type]
            material_coverage_score=top.material_coverage_score,
            study_completion_pct=top.study_completion_pct,
            mastery_status=mast.mastery_status if mast else "not_assessed",  # type: ignore[arg-type]
            mastery_score=mast.mastery_score if mast else None,
            evidence=evs,
        )
        topics_out.append(detail)

        b = unit_buckets.setdefault(
            top.unit_number,
            {
                "unit_number": top.unit_number,
                "unit_title": top.unit_title,
                "topics": [],
                "leaf_topics": [],
                "main_count": 0,
                "sub_count": 0,
            },
        )
        b["topics"].append(detail)
        if detail.node_level == "subtopic":
            b["sub_count"] += 1
        else:
            b["main_count"] += 1
        if top.id not in parent_ids:
            b["leaf_topics"].append(detail)

    units_out: list[SyllabusUnitGroup] = []
    for u_num in sorted(unit_buckets.keys()):
        b = unit_buckets[u_num]
        leaves: list[SyllabusTopicDetail] = b["leaf_topics"] or b["topics"]
        c_cnt = sum(1 for t in leaves if t.material_coverage_status == "covered")
        p_cnt = sum(1 for t in leaves if t.material_coverage_status == "partial")
        cov_pct = round(((c_cnt + 0.5 * p_cnt) / max(1, len(leaves))) * 100.0, 2)
        comp_pct = round(sum(t.study_completion_pct for t in leaves) / max(1, len(leaves)), 2)

        assessed = [t for t in leaves if t.mastery_status != "not_assessed" and t.mastery_score is not None]
        if not assessed:
            mast_summary = "Not Assessed"
        else:
            avg_m = sum(float(t.mastery_score or 0.0) for t in assessed) / len(assessed)
            mast_summary = f"{avg_m * 100:.0f}% ({len(assessed)}/{len(leaves)} assessed)"

        units_out.append(
            SyllabusUnitGroup(
                unit_number=b["unit_number"],
                unit_title=b["unit_title"],
                topic_count=b["main_count"],
                subtopic_count=b["sub_count"],
                coverage_pct=cov_pct,
                completion_pct=comp_pct,
                mastery_summary=mast_summary,
                topics=b["topics"],
            )
        )

    return SyllabusCoverageResponse(
        syllabus_id=report.syllabus_id,
        subject_id=report.subject_id,
        source_filename=getattr(report, "source_filename", ""),
        material_coverage_pct=report.material_coverage_pct,
        covered_count=report.covered_count,
        partial_count=report.partial_count,
        missing_count=report.missing_count,
        cached=getattr(report, "cached", False),
        units=units_out,
        topics=topics_out,
    )


@router.post(
    "",
    response_model=SubjectResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_dependency("default", 120))],
    summary="Create a new study subject",
)
def create_subject(
    payload: SubjectCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SubjectResponse:
    exists = db.query(Subject).filter(Subject.user_id == current_user.id, Subject.code == payload.code).first()
    if exists is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Subject code '{payload.code}' already exists.")
    subj = Subject(
        user_id=current_user.id,
        name=payload.name.strip(),
        code=payload.code,
        exam_date=payload.exam_date,
        daily_hours_pref=payload.daily_hours_pref,
        notes=payload.notes.strip() if payload.notes else None,
        is_archived=False,
    )
    db.add(subj)
    db.commit()
    db.refresh(subj)
    return SubjectResponse(
        id=subj.id,
        name=subj.name,
        code=subj.code,
        exam_date=subj.exam_date,
        daily_hours_pref=subj.daily_hours_pref,
        notes=subj.notes,
        is_archived=bool(subj.is_archived),
        created_at=subj.created_at,
    )


def _subject_to_response(db: Session, user_id: str, subj: Subject) -> SubjectResponse:
    latest_syl = (
        db.query(Syllabus)
        .filter(Syllabus.subject_id == subj.id, Syllabus.user_id == user_id)
        .order_by(Syllabus.parsed_at.desc())
        .first()
    )
    t_cnt = db.query(SyllabusTopic).filter(SyllabusTopic.syllabus_id == latest_syl.id).count() if latest_syl else 0
    return SubjectResponse(
        id=subj.id,
        name=subj.name,
        code=subj.code,
        exam_date=subj.exam_date,
        daily_hours_pref=getattr(subj, "daily_hours_pref", None),
        notes=getattr(subj, "notes", None),
        is_archived=bool(getattr(subj, "is_archived", False)),
        created_at=subj.created_at,
        latest_syllabus_id=latest_syl.id if latest_syl else None,
        material_coverage_pct=latest_syl.material_coverage_pct if latest_syl else 0.0,
        topic_count=t_cnt,
    )


@router.get("", response_model=list[SubjectResponse], summary="List subjects for authenticated user")
def list_subjects(
    include_archived: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[SubjectResponse]:
    q = db.query(Subject).filter(Subject.user_id == current_user.id)
    if not include_archived:
        q = q.filter(Subject.is_archived.is_(False))
    subjects = q.order_by(Subject.created_at.desc()).all()
    return [_subject_to_response(db, current_user.id, subj) for subj in subjects]


@router.patch("/{subject_id}", response_model=SubjectResponse, summary="Edit subject metadata, exam date, study prefs, or archive status")
def patch_subject(
    subject_id: str,
    payload: SubjectUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SubjectResponse:
    try:
        subj = update_subject_metadata(
            db,
            current_user.id,
            subject_id,
            name=payload.name,
            code=payload.code,
            exam_date=payload.exam_date,
            clear_exam_date=payload.clear_exam_date,
            daily_hours_pref=payload.daily_hours_pref,
            notes=payload.notes,
            is_archived=payload.is_archived,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _subject_to_response(db, current_user.id, subj)


@router.get("/{subject_id}/impact", response_model=SubjectImpactResponse, summary="Preview associated records before deleting a subject")
def subject_impact(
    subject_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SubjectImpactResponse:
    try:
        data = get_subject_deletion_impact(db, current_user.id, subject_id)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return SubjectImpactResponse(**data)


@router.delete("/{subject_id}", response_model=SubjectDeleteResponse, summary="Delete subject with optional material deletion or reassignment")
def delete_subject(
    subject_id: str,
    request: Request,
    delete_materials: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SubjectDeleteResponse:
    vstore = get_vector_store(request)
    try:
        res = delete_subject_cascade(
            db,
            vstore,
            current_user.id,
            subject_id,
            delete_materials=delete_materials,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return SubjectDeleteResponse(**res)


@router.post(
    "/{subject_id}/syllabus/preview",
    response_model=SyllabusPreviewResponse,
    summary="Preview parsed syllabus hierarchy & topic preservation before replacing",
)
def preview_syllabus_text(
    subject_id: str,
    payload: SyllabusTextUploadRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SyllabusPreviewResponse:
    try:
        prev = preview_syllabus_for_subject(
            db=db,
            user_id=current_user.id,
            subject_id=subject_id,
            source_filename=payload.source_filename,
            raw_text=payload.raw_text,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return SyllabusPreviewResponse(**prev)


@router.post(
    "/{subject_id}/syllabus/file/preview",
    response_model=SyllabusPreviewResponse,
    summary="Preview parsed PDF/DOCX/TXT syllabus file before replacing",
)
async def preview_syllabus_file(
    subject_id: str,
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SyllabusPreviewResponse:
    _get_owned_subject(db, current_user.id, subject_id)
    dest = get_upload_root(request) / current_user.id / "syllabi_preview"
    saved_path, orig_name = await save_validated_upload(file, dest, str(uuid.uuid4()))
    try:
        prev = preview_syllabus_for_subject(
            db=db,
            user_id=current_user.id,
            subject_id=subject_id,
            source_filename=orig_name,
            file_path=saved_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        try:
            saved_path.unlink(missing_ok=True)
        except OSError:
            pass
    return SyllabusPreviewResponse(**prev)


@router.post(
    "/{subject_id}/syllabus",
    response_model=SyllabusCoverageResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 40))],
    summary="Upload raw syllabus text or parse arbitrary subject syllabus topics",
)
def upload_syllabus_text(
    subject_id: str,
    payload: SyllabusTextUploadRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SyllabusCoverageResponse:
    _get_owned_subject(db, current_user.id, subject_id)
    try:
        syl = create_syllabus_for_subject(
            db=db,
            user_id=current_user.id,
            subject_id=subject_id,
            source_filename=payload.source_filename,
            raw_text=payload.raw_text,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    vstore = get_vector_store(request)
    report = map_syllabus_coverage(db, vstore, user_id=current_user.id, syllabus_id=syl.id)
    return _build_coverage_response(db, report)


@router.post(
    "/{subject_id}/syllabus/file",
    response_model=SyllabusCoverageResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 40))],
    summary="Upload a PDF/DOCX/TXT syllabus file and map initial material coverage",
)
async def upload_syllabus_file(
    subject_id: str,
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SyllabusCoverageResponse:
    _get_owned_subject(db, current_user.id, subject_id)
    dest = get_upload_root(request) / current_user.id / "syllabi"
    saved_path, orig_name = await save_validated_upload(file, dest, str(uuid.uuid4()))
    try:
        syl = create_syllabus_for_subject(
            db=db,
            user_id=current_user.id,
            subject_id=subject_id,
            source_filename=orig_name,
            file_path=saved_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    vstore = get_vector_store(request)
    report = map_syllabus_coverage(db, vstore, user_id=current_user.id, syllabus_id=syl.id)
    return _build_coverage_response(db, report)


@router.get(
    "/{subject_id}/coverage",
    response_model=SyllabusCoverageResponse,
    summary="Return cached hierarchical syllabus coverage or recompute when dirty/requested",
)
def get_subject_coverage(
    subject_id: str,
    request: Request,
    refresh: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SyllabusCoverageResponse:
    _get_owned_subject(db, current_user.id, subject_id)
    syl = (
        db.query(Syllabus)
        .filter(Syllabus.subject_id == subject_id, Syllabus.user_id == current_user.id)
        .order_by(Syllabus.parsed_at.desc())
        .first()
    )
    if syl is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No syllabus uploaded for this subject yet.")

    if not refresh and not getattr(syl, "coverage_dirty", False):
        report = get_cached_coverage_report(db, user_id=current_user.id, syllabus_id=syl.id, mark_cached=True)
    else:
        vstore = get_vector_store(request)
        report = map_syllabus_coverage(db, vstore, user_id=current_user.id, syllabus_id=syl.id)
    return _build_coverage_response(db, report)


@router.post(
    "/{subject_id}/coverage/refresh",
    response_model=SyllabusCoverageResponse,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 30))],
    summary="Explicitly recompute BGE-small + lexical multi-signal syllabus coverage mapping",
)
def refresh_subject_coverage(
    subject_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SyllabusCoverageResponse:
    _get_owned_subject(db, current_user.id, subject_id)
    syl = (
        db.query(Syllabus)
        .filter(Syllabus.subject_id == subject_id, Syllabus.user_id == current_user.id)
        .order_by(Syllabus.parsed_at.desc())
        .first()
    )
    if syl is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No syllabus uploaded for this subject yet.")
    vstore = get_vector_store(request)
    report = map_syllabus_coverage(db, vstore, user_id=current_user.id, syllabus_id=syl.id)
    return _build_coverage_response(db, report)


@router.post(
    "/{subject_id}/syllabus/reparse",
    response_model=SyllabusCoverageResponse,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 20))],
    summary="Re-parse stored syllabus with hierarchical Unit->Topic->Subtopic extractor and remap coverage",
)
def reparse_subject_syllabus(
    subject_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SyllabusCoverageResponse:
    _get_owned_subject(db, current_user.id, subject_id)
    syl = (
        db.query(Syllabus)
        .filter(Syllabus.subject_id == subject_id, Syllabus.user_id == current_user.id)
        .order_by(Syllabus.parsed_at.desc())
        .first()
    )
    if syl is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No syllabus found to reparse.")
    syl_dir = get_upload_root(request) / current_user.id / "syllabi"
    fallback_file = None
    if syl_dir.exists():
        matches = list(syl_dir.glob(f"*_{syl.source_filename.replace(' ', '_')}")) + list(syl_dir.glob("*"))
        if matches:
            fallback_file = sorted(matches, key=lambda p: p.stat().st_mtime, reverse=True)[0]
    try:
        updated_syl = reparse_existing_syllabus(
            db, user_id=current_user.id, syllabus_id=syl.id, fallback_file_path=fallback_file
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    vstore = get_vector_store(request)
    report = map_syllabus_coverage(db, vstore, user_id=current_user.id, syllabus_id=updated_syl.id)
    return _build_coverage_response(db, report)


@router.patch(
    "/{subject_id}/syllabus/topics/{topic_id}",
    response_model=SyllabusCoverageResponse,
    summary="Rename, change unit, or move a syllabus topic/subtopic",
)
def patch_syllabus_topic(
    subject_id: str,
    topic_id: str,
    payload: SyllabusTopicUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SyllabusCoverageResponse:
    try:
        top = update_syllabus_topic(
            db,
            user_id=current_user.id,
            subject_id=subject_id,
            topic_id=topic_id,
            topic_title=payload.topic_title,
            unit_number=payload.unit_number,
            unit_title=payload.unit_title,
            parent_topic_id=payload.parent_topic_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    report = get_cached_coverage_report(db, user_id=current_user.id, syllabus_id=top.syllabus_id)
    return _build_coverage_response(db, report)


@router.post(
    "/{subject_id}/syllabus/topics/{source_topic_id}/merge",
    response_model=SyllabusCoverageResponse,
    summary="Merge a fragmented syllabus topic into another target topic",
)
def merge_topic_endpoint(
    subject_id: str,
    source_topic_id: str,
    payload: SyllabusTopicMergeRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SyllabusCoverageResponse:
    try:
        dst = merge_syllabus_topics(
            db,
            user_id=current_user.id,
            subject_id=subject_id,
            source_topic_id=source_topic_id,
            target_topic_id=payload.target_topic_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    report = get_cached_coverage_report(db, user_id=current_user.id, syllabus_id=dst.syllabus_id)
    return _build_coverage_response(db, report)


@router.delete(
    "/{subject_id}/syllabus/topics/{topic_id}",
    response_model=SyllabusCoverageResponse,
    summary="Delete an erroneous syllabus topic",
)
def remove_syllabus_topic(
    subject_id: str,
    topic_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SyllabusCoverageResponse:
    _get_owned_subject(db, current_user.id, subject_id)
    syl = (
        db.query(Syllabus)
        .filter(Syllabus.subject_id == subject_id, Syllabus.user_id == current_user.id)
        .order_by(Syllabus.parsed_at.desc())
        .first()
    )
    if syl is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Syllabus not found.")
    try:
        delete_syllabus_topic(db, user_id=current_user.id, subject_id=subject_id, topic_id=topic_id)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    report = get_cached_coverage_report(db, user_id=current_user.id, syllabus_id=syl.id)
    return _build_coverage_response(db, report)
