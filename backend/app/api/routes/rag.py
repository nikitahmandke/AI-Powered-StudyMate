"""Grounded RAG Q&A and persistent chat session history endpoints."""

from __future__ import annotations

import json
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.api.deps import get_vector_store
from app.core.rate_limit import rate_limit_dependency
from app.core.security import get_current_user
from app.db.models import ChatMessage, ChatSession, Document, Subject, Syllabus, SyllabusTopic, User
from app.db.session import get_db
from app.schemas.contracts import (
    ChatMessageOut,
    ChatSessionSummary,
    RAGAskRequest,
    RAGAskWithSessionResponse,
)
from app.services.rag_service import answer_grounded_question

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post(
    "/ask",
    response_model=RAGAskWithSessionResponse,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 45))],
    summary="Ask a question grounded strictly in user-isolated uploaded materials with citations",
)
def ask_rag(
    payload: RAGAskRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RAGAskWithSessionResponse:
    if payload.subject_id:
        subj = db.get(Subject, payload.subject_id)
        if subj is None or subj.user_id != current_user.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Subject not found.")

    session: ChatSession | None = None
    if payload.session_id:
        session = db.get(ChatSession, payload.session_id)
        if session is None or session.user_id != current_user.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    else:
        title = payload.question.strip()[:80] or "StudyMate QA Session"
        session = ChatSession(user_id=current_user.id, subject_id=payload.subject_id, title=title)
        db.add(session)
        db.flush()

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

    vstore = get_vector_store(request)
    rag_res = answer_grounded_question(
        vector_store=vstore,
        user_id=current_user.id,
        question=payload.question,
        subject_id=payload.subject_id,
        document_ids=valid_doc_ids,
        top_k=payload.top_k,
    )

    user_msg = ChatMessage(
        session_id=session.id,
        role="user",
        content=payload.question.strip(),
        abstained=False,
        ai_generated=False,
    )
    assistant_msg = ChatMessage(
        session_id=session.id,
        role="assistant",
        content=rag_res.answer,
        citations_json=json.dumps([c.model_dump(mode="json") for c in rag_res.citations]),
        abstained=rag_res.abstained,
        ai_generated=True,
    )
    db.add_all([user_msg, assistant_msg])
    db.commit()
    db.refresh(user_msg)
    db.refresh(assistant_msg)

    return RAGAskWithSessionResponse(
        answer=rag_res.answer,
        abstained=rag_res.abstained,
        ai_generated=rag_res.ai_generated,
        citations=rag_res.citations,
        retrieval_max_score=rag_res.retrieval_max_score,
        timestamp=rag_res.timestamp,
        session_id=session.id,
        user_message_id=user_msg.id,
        assistant_message_id=assistant_msg.id,
    )


@router.get("/sessions", response_model=list[ChatSessionSummary], summary="List user's RAG chat sessions")
def list_chat_sessions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ChatSessionSummary]:
    rows = (
        db.query(ChatSession)
        .filter(ChatSession.user_id == current_user.id)
        .order_by(ChatSession.created_at.desc())
        .all()
    )
    return [
        ChatSessionSummary(id=r.id, subject_id=r.subject_id, title=r.title, created_at=r.created_at)
        for r in rows
    ]


@router.get(
    "/sessions/{session_id}/messages",
    response_model=list[ChatMessageOut],
    summary="Get messages and verified citations for a user-owned chat session",
)
def get_session_messages(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ChatMessageOut]:
    session = db.get(ChatSession, session_id)
    if session is None or session.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    msgs = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )
    return [
        ChatMessageOut(
            id=m.id,
            session_id=m.session_id,
            role=m.role,
            content=m.content,
            citations=json.loads(m.citations_json) if m.citations_json else [],
            abstained=m.abstained,
            ai_generated=m.ai_generated,
            created_at=m.created_at,
        )
        for m in msgs
    ]


@router.get("/suggestions", response_model=list[str], summary="Get grounded topic-derived suggested questions")
def get_rag_suggestions(
    subject_id: str | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[str]:
    """Derive dynamic suggested study questions strictly from the user's covered syllabus topics."""
    q = (
        db.query(SyllabusTopic)
        .join(Syllabus, SyllabusTopic.syllabus_id == Syllabus.id)
        .filter(
            Syllabus.user_id == current_user.id,
            SyllabusTopic.material_coverage_status.in_(["covered", "partial"]),
        )
    )
    if subject_id:
        q = q.filter(Syllabus.subject_id == subject_id)
    topics = q.order_by(SyllabusTopic.material_coverage_score.desc()).limit(6).all()
    if not topics:
        return []
    templates = [
        lambda t: f"What is {t}?",
        lambda t: f"Explain the key concepts and examples of {t}.",
        lambda t: f"Summarize {t} for exam revision.",
    ]
    return [templates[i % len(templates)](top.topic_title) for i, top in enumerate(topics)]
