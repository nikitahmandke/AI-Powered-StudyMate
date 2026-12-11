"""Safe Subject & Material management services (edit, archive, reassign, impact, cascading delete)."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.db.chroma_client import StudyMateVectorStore
from app.db.models import (
    BackgroundJob,
    ChatSession,
    Document,
    DocumentChunk,
    DuplicateGroup,
    Quiz,
    RevisionArtifact,
    StudyPlan,
    StudyTask,
    Subject,
    Syllabus,
    SyllabusTopic,
    TopicMapping,
    TopicMastery,
)
from app.services.job_manager import get_job_manager
from app.services.revision_service import invalidate_revision_cache
from app.services.syllabus_service import map_syllabus_coverage


def get_subject_deletion_impact(db: Session, user_id: str, subject_id: str) -> dict[str, Any]:
    """Return exact counts of records associated with a subject before user-confirmed deletion."""
    subj = db.get(Subject, subject_id)
    if subj is None or subj.user_id != user_id:
        raise PermissionError("Subject not found.")

    syllabi = db.query(Syllabus).filter(Syllabus.user_id == user_id, Syllabus.subject_id == subject_id).all()
    syl_ids = [s.id for s in syllabi]
    topic_ids: list[str] = []
    if syl_ids:
        topic_ids = [r[0] for r in db.query(SyllabusTopic.id).filter(SyllabusTopic.syllabus_id.in_(syl_ids)).all()]

    docs_cnt = db.query(Document).filter(Document.user_id == user_id, Document.subject_id == subject_id).count()
    tasks_cnt = db.query(StudyTask).filter(StudyTask.topic_id.in_(topic_ids)).count() if topic_ids else 0
    quizzes_cnt = db.query(Quiz).filter(Quiz.user_id == user_id, Quiz.topic_id.in_(topic_ids)).count() if topic_ids else 0
    mastery_cnt = (
        db.query(TopicMastery)
        .filter(TopicMastery.user_id == user_id, TopicMastery.topic_id.in_(topic_ids), TopicMastery.attempts_count > 0)
        .count()
        if topic_ids
        else 0
    )
    rev_cnt = (
        db.query(RevisionArtifact).filter(RevisionArtifact.user_id == user_id, RevisionArtifact.subject_id == subject_id).count()
    )
    chat_cnt = db.query(ChatSession).filter(ChatSession.user_id == user_id, ChatSession.subject_id == subject_id).count()

    return {
        "subject_id": subj.id,
        "subject_name": subj.name,
        "documents_count": docs_cnt,
        "syllabi_count": len(syllabi),
        "topics_count": len(topic_ids),
        "study_tasks_count": tasks_cnt,
        "quizzes_count": quizzes_cnt,
        "revision_artifacts_count": rev_cnt,
        "chat_sessions_count": chat_cnt,
        "mastery_records_count": mastery_cnt,
    }


def update_subject_metadata(
    db: Session,
    user_id: str,
    subject_id: str,
    *,
    name: str | None = None,
    code: str | None = None,
    exam_date=None,
    clear_exam_date: bool = False,
    daily_hours_pref: float | None = None,
    notes: str | None = None,
    is_archived: bool | None = None,
) -> Subject:
    """Update subject name, code, exam date, study preferences, notes, or archive flag."""
    subj = db.get(Subject, subject_id)
    if subj is None or subj.user_id != user_id:
        raise PermissionError("Subject not found.")

    if code is not None and code != subj.code:
        conflict = (
            db.query(Subject)
            .filter(Subject.user_id == user_id, Subject.code == code, Subject.id != subj.id)
            .first()
        )
        if conflict is not None:
            raise ValueError(f"Subject code '{code}' already exists.")
        subj.code = code

    renamed = False
    if name is not None and name.strip() and name.strip() != subj.name:
        subj.name = name.strip()
        renamed = True
    if clear_exam_date:
        subj.exam_date = None
    elif exam_date is not None:
        subj.exam_date = exam_date
    if daily_hours_pref is not None:
        subj.daily_hours_pref = float(daily_hours_pref)
    if notes is not None:
        subj.notes = notes.strip() or None
    if is_archived is not None:
        subj.is_archived = bool(is_archived)

    if renamed:
        invalidate_revision_cache(db, user_id, subject_id=subj.id)

    db.commit()
    db.refresh(subj)
    return subj


def _safe_remove_disk_file_if_unreferenced(db: Session, user_id: str, doc: Document) -> bool:
    """Delete physical file (and sibling _transcript.txt if any) only when no other document references it."""
    path_str = doc.storage_path
    if not path_str:
        return False
    other_refs = (
        db.query(Document.id)
        .filter(Document.storage_path == path_str, Document.id != doc.id)
        .count()
    )
    if other_refs > 0:
        return False
    removed = False
    p = Path(path_str)
    if p.exists() and p.is_file():
        try:
            p.unlink()
            removed = True
        except OSError:
            removed = False
    return removed


def delete_user_document(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    doc_id: str,
    *,
    recompute_coverage: bool = True,
) -> dict[str, Any]:
    """Safely cancel jobs, purge Chroma & DB records, invalidate caches, refresh coverage, and remove orphan files."""
    doc = db.get(Document, doc_id)
    if doc is None or doc.user_id != user_id:
        raise PermissionError("Document not found.")

    old_subject_id = doc.subject_id

    # 1. Cancel any queued or running background jobs associated with this document
    jm = get_job_manager()
    cancelled_jobs = 0
    active_jobs = (
        db.query(BackgroundJob)
        .filter(BackgroundJob.user_id == user_id, BackgroundJob.status.in_(["queued", "running", "waiting_hitl"]))
        .all()
    )
    for job in active_jobs:
        rj = job.result_json or ""
        if doc.id in rj or (doc.original_filename and doc.original_filename in rj):
            try:
                jm.request_cancel(db, user_id, job.id)
                cancelled_jobs += 1
            except Exception:
                pass

    # 2. Identify affected syllabus topics from TopicMapping before cascade deletion
    chunk_ids = [r[0] for r in db.query(DocumentChunk.id).filter(DocumentChunk.document_id == doc.id).all()]
    affected_topic_ids: list[str] = []
    if chunk_ids:
        affected_topic_ids = [
            r[0]
            for r in db.query(TopicMapping.topic_id).filter(TopicMapping.chunk_id.in_(chunk_ids)).distinct().all()
        ]
        db.query(TopicMapping).filter(TopicMapping.chunk_id.in_(chunk_ids)).delete(synchronize_session=False)

    db.query(DuplicateGroup).filter(
        DuplicateGroup.user_id == user_id,
        (DuplicateGroup.primary_doc_id == doc.id) | (DuplicateGroup.duplicate_doc_id == doc.id),
    ).delete(synchronize_session=False)

    # 3. Delete Chroma vectors first while doc_id is valid
    vector_store.delete_user_document(user_id=user_id, doc_id=doc.id)

    # 4. Invalidate affected RevisionArtifact caches and mark user's syllabi dirty
    invalidate_revision_cache(db, user_id, subject_id=old_subject_id, topic_ids=affected_topic_ids or None)
    syllabi_marked = db.query(Syllabus).filter(Syllabus.user_id == user_id).update({"coverage_dirty": True})

    # 5. Check disk cleanup only if unreferenced elsewhere
    removed_disk = _safe_remove_disk_file_if_unreferenced(db, user_id, doc)

    # 6. Delete Document (cascades DocumentChunk rows cleanly; historical QuizAttempts remain intact)
    deleted_chunks_count = len(chunk_ids)
    db.delete(doc)
    db.commit()

    # 7. Recalculate affected syllabus coverage & pending planner material flags if requested
    if recompute_coverage:
        syl_q = db.query(Syllabus).filter(Syllabus.user_id == user_id)
        if old_subject_id:
            syl_q = syl_q.filter(Syllabus.subject_id == old_subject_id)
        for syl in syl_q.all():
            try:
                map_syllabus_coverage(db, vector_store, user_id=user_id, syllabus_id=syl.id)
            except Exception:
                pass

    return {
        "deleted_document_id": doc_id,
        "cancelled_jobs": cancelled_jobs,
        "deleted_chunks": deleted_chunks_count,
        "removed_disk_file": removed_disk,
        "syllabi_marked_dirty": int(syllabi_marked or 0),
    }


def patch_user_document(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    doc_id: str,
    *,
    original_filename: str | None = None,
    subject_id: str | None = None,
    update_subject: bool = False,
) -> Document:
    """Rename a material and/or reassign it to another subject, updating ChromaDB metadata & caches."""
    doc = db.get(Document, doc_id)
    if doc is None or doc.user_id != user_id:
        raise PermissionError("Document not found.")

    old_subject_id = doc.subject_id
    new_name = original_filename.strip() if original_filename is not None else None
    if new_name is not None:
        if not new_name:
            raise ValueError("Filename cannot be empty.")
        doc.original_filename = new_name

    if update_subject:
        if subject_id:
            subj = db.get(Subject, subject_id)
            if subj is None or subj.user_id != user_id:
                raise PermissionError("Target subject not found.")
        doc.subject_id = subject_id or None

    db.flush()
    vector_store.update_document_metadata(
        user_id=user_id,
        doc_id=doc.id,
        subject_id=doc.subject_id,
        update_subject=update_subject,
        source_filename=new_name,
    )

    if update_subject or new_name is not None:
        db.query(Syllabus).filter(Syllabus.user_id == user_id).update({"coverage_dirty": True})
        if old_subject_id:
            invalidate_revision_cache(db, user_id, subject_id=old_subject_id)
        if doc.subject_id:
            invalidate_revision_cache(db, user_id, subject_id=doc.subject_id)

    db.commit()
    db.refresh(doc)
    return doc


def delete_subject_cascade(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    subject_id: str,
    *,
    delete_materials: bool = False,
) -> dict[str, Any]:
    """Delete a subject, choosing whether to delete or retain associated materials as unassigned."""
    subj = db.get(Subject, subject_id)
    if subj is None or subj.user_id != user_id:
        raise PermissionError("Subject not found.")

    docs = db.query(Document).filter(Document.user_id == user_id, Document.subject_id == subject_id).all()
    affected_docs = len(docs)
    deleted_docs = 0
    reassigned_docs = 0

    if delete_materials:
        for d in docs:
            delete_user_document(db, vector_store, user_id, d.id, recompute_coverage=False)
            deleted_docs += 1
    else:
        for d in docs:
            d.subject_id = None
            vector_store.update_document_metadata(
                user_id=user_id,
                doc_id=d.id,
                subject_id=None,
                update_subject=True,
            )
            reassigned_docs += 1

    # Remove revision artifacts, unlink chat sessions, and delete subject (cascades syllabi/topics/tasks/mastery)
    db.query(RevisionArtifact).filter(
        RevisionArtifact.user_id == user_id,
        RevisionArtifact.subject_id == subject_id,
    ).delete(synchronize_session=False)
    db.query(ChatSession).filter(
        ChatSession.user_id == user_id,
        ChatSession.subject_id == subject_id,
    ).update({"subject_id": None}, synchronize_session=False)

    # Clear Quiz.topic_id before SyllabusTopic cascade to guarantee historical quizzes survive safely
    syl_ids = [r[0] for r in db.query(Syllabus.id).filter(Syllabus.subject_id == subject_id).all()]
    if syl_ids:
        t_ids = [r[0] for r in db.query(SyllabusTopic.id).filter(SyllabusTopic.syllabus_id.in_(syl_ids)).all()]
        if t_ids:
            db.query(Quiz).filter(Quiz.topic_id.in_(t_ids)).update({"topic_id": None}, synchronize_session=False)

    db.delete(subj)
    db.flush()

    # Delete any StudyPlan left completely empty after task cascade
    plans = db.query(StudyPlan).filter(StudyPlan.user_id == user_id).all()
    for p in plans:
        if db.query(StudyTask).filter(StudyTask.plan_id == p.id).count() == 0:
            db.delete(p)

    db.commit()
    return {
        "deleted_subject_id": subject_id,
        "delete_materials": delete_materials,
        "affected_documents": affected_docs,
        "deleted_documents": deleted_docs,
        "reassigned_unassigned_documents": reassigned_docs,
    }
