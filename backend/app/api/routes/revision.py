"""FastAPI routes for Batch 6 Smart Revision Workspace & SM-2 flashcard tracking."""

from __future__ import annotations

import json
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_vector_store
from app.core.security import get_current_user
from app.db.chroma_client import StudyMateVectorStore
from app.db.models import Document, FlashcardReview, RevisionArtifact, User
from app.db.session import get_db
from app.schemas.contracts import (
    FlashcardReviewRequest,
    FlashcardReviewResponse,
    RevisionArtifactResponse,
    RevisionGenerateRequest,
)
from app.services.revision_service import (
    _attach_review_states,
    generate_or_get_revision,
    record_flashcard_review,
)

router = APIRouter(prefix="/revision", tags=["revision"])


def _to_response(db: Session, user_id: str, art: RevisionArtifact) -> RevisionArtifactResponse:
    content = json.loads(art.content_json) if art.content_json else {}
    if art.mode == "flashcards" and not art.insufficient_evidence:
        content = _attach_review_states(db, user_id, art.topic_id, content)
    citations = json.loads(art.citations_json) if art.citations_json else []
    msg = content.get("message") if art.insufficient_evidence else None
    return RevisionArtifactResponse(
        id=art.id,
        subject_id=art.subject_id,
        topic_id=art.topic_id,
        mode=art.mode,
        concept_title=art.concept_title,
        insufficient_evidence=art.insufficient_evidence,
        message=msg,
        content=content,
        citations=citations,
        updated_at=art.updated_at,
    )


@router.post("/generate", response_model=RevisionArtifactResponse, summary="Generate or fetch cached Smart Revision resource")
def generate_revision(
    payload: RevisionGenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: StudyMateVectorStore = Depends(get_vector_store),
) -> RevisionArtifactResponse:
    valid_doc_ids: list[str] | None = None
    if payload.document_ids:
        owned = (
            db.query(Document.id)
            .filter(Document.user_id == current_user.id, Document.id.in_(payload.document_ids))
            .all()
        )
        valid_doc_ids = [r[0] for r in owned]
        if not valid_doc_ids:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Selected source documents not found.")

    art = generate_or_get_revision(
        db=db,
        vector_store=vector_store,
        user_id=current_user.id,
        subject_id=payload.subject_id,
        topic_id=payload.topic_id,
        unit_number=payload.unit_number,
        document_ids=valid_doc_ids,
        mode=payload.mode,
        force_refresh=payload.force_refresh,
    )
    return _to_response(db, current_user.id, art)


@router.get("/artifacts", response_model=list[RevisionArtifactResponse], summary="List saved Smart Revision artifacts for topic/subject")
def list_revision_artifacts(
    subject_id: str | None = Query(default=None),
    topic_id: str | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[RevisionArtifactResponse]:
    q = db.query(RevisionArtifact).filter(RevisionArtifact.user_id == current_user.id)
    if subject_id:
        q = q.filter(RevisionArtifact.subject_id == subject_id)
    if topic_id:
        q = q.filter(RevisionArtifact.topic_id == topic_id)
    items = q.order_by(RevisionArtifact.updated_at.desc()).limit(30).all()
    return [_to_response(db, current_user.id, a) for a in items]


@router.post("/flashcards/review", response_model=FlashcardReviewResponse, summary="Record SM-2 Known / Needs Revision flashcard feedback")
def review_flashcard(
    payload: FlashcardReviewRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FlashcardReviewResponse:
    if not payload.card_key.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="card_key is required.")
    rev, created_task, note = record_flashcard_review(
        db=db,
        user_id=current_user.id,
        card_key=payload.card_key,
        front=payload.front,
        back=payload.back,
        confidence_label=payload.confidence_label,
        topic_id=payload.topic_id,
        artifact_id=payload.artifact_id,
    )
    return FlashcardReviewResponse(
        id=rev.id,
        card_key=rev.card_key,
        topic_id=rev.topic_id,
        confidence_label=rev.confidence_label,
        ease_factor=rev.ease_factor,
        interval_days=rev.interval_days,
        repetitions=rev.repetitions,
        next_review_at=rev.next_review_at,
        planner_task_created=created_task,
        note=note,
    )


@router.get("/reviews/summary", summary="Get upcoming and flagged flashcard spaced-repetition summary")
def get_review_summary(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    reviews = (
        db.query(FlashcardReview)
        .filter(FlashcardReview.user_id == current_user.id)
        .order_by(FlashcardReview.next_review_at.asc())
        .all()
    )
    flagged = [r for r in reviews if r.confidence_label == "needs_revision"]
    return {
        "total_reviewed": len(reviews),
        "needs_revision_count": len(flagged),
        "known_count": len(reviews) - len(flagged),
        "upcoming": [
            {
                "card_key": r.card_key,
                "topic_id": r.topic_id,
                "front": r.front,
                "confidence_label": r.confidence_label,
                "interval_days": r.interval_days,
                "next_review_at": r.next_review_at.isoformat() if r.next_review_at else None,
            }
            for r in reviews[:15]
        ],
    }
