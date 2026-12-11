"""Quiz generation (sync or background SSE job), listing, and adaptive assessment submission endpoints."""

from __future__ import annotations

import json
import uuid
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.agents.graph import invoke_studymate_workflow
from app.api.deps import (
    get_checkpoint_db_path,
    get_session_factory,
    get_vector_store,
    get_vector_store_factory,
)
from app.core.rate_limit import rate_limit_dependency
from app.core.security import get_current_user
from app.db.models import Document, Quiz, QuizQuestion, Subject, Syllabus, SyllabusTopic, User
from app.db.session import get_db
from app.schemas.contracts import (
    QuizDetailResponse,
    QuizGenerateRequest,
    QuizQuestionFeedback,
    QuizQuestionPublic,
    QuizSubmitRequest,
    QuizSubmitResponse,
)
from app.services.job_manager import get_job_manager
from app.services.progress_service import grade_question_response
from app.services.quiz_service import generate_topic_quiz

router = APIRouter(prefix="/quizzes", tags=["quizzes"])


def _serialize_quiz(db: Session, quiz: Quiz, warning_message: str | None = None) -> QuizDetailResponse:
    qs = db.query(QuizQuestion).filter(QuizQuestion.quiz_id == quiz.id).all()
    # Reveal answer upfront ONLY for self-study flashcards; keep MCQs/descriptive/conceptual hidden until submit!
    include_back = quiz.quiz_type == "flashcard"
    items = [
        QuizQuestionPublic(
            question_id=q.id,
            question_text=q.question_text,
            options=json.loads(q.options_json) if q.options_json else [],
            source_citation=q.source_citation,
            grounding_verified=q.grounding_verified,
            correct_answer=q.correct_answer if include_back else None,
            explanation=q.explanation if include_back else None,
        )
        for q in qs
    ]
    return QuizDetailResponse(
        quiz_id=quiz.id,
        status="completed",
        topic_id=quiz.topic_id,
        difficulty=quiz.difficulty,
        quiz_type=quiz.quiz_type,
        question_count=len(items),
        warning_message=warning_message,
        created_at=quiz.created_at,
        questions=items,
    )


@router.post(
    "/generate",
    response_model=QuizDetailResponse,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 35))],
    summary="Generate difficulty-calibrated grounded MCQs, flashcards, or descriptive questions",
)
def generate_quiz_endpoint(
    payload: QuizGenerateRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> QuizDetailResponse:
    if payload.subject_id:
        subj = db.get(Subject, payload.subject_id)
        if subj is None or subj.user_id != current_user.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Subject not found.")
    if payload.topic_id:
        topic = db.get(SyllabusTopic, payload.topic_id)
        if topic is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Topic not found.")
        syl = db.get(Syllabus, topic.syllabus_id)
        if syl is None or syl.user_id != current_user.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Topic not found.")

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

    if payload.background:
        job = get_job_manager().submit_quiz_job(
            db=db,
            user_id=current_user.id,
            topic_id=payload.topic_id,
            subject_id=payload.subject_id,
            unit_number=payload.unit_number,
            document_ids=valid_doc_ids,
            difficulty=payload.difficulty,
            quiz_type=payload.quiz_type,
            num_questions=payload.num_questions,
            session_factory=get_session_factory(request),
            vector_store_factory=get_vector_store_factory(request),
        )
        return QuizDetailResponse(
            quiz_id=None,
            status=job.status,
            topic_id=payload.topic_id,
            difficulty=payload.difficulty,
            quiz_type=payload.quiz_type,
            question_count=0,
            questions=[],
            job_id=job.id,
        )

    summary = generate_topic_quiz(
        db=db,
        vector_store=get_vector_store(request),
        user_id=current_user.id,
        topic_id=payload.topic_id,
        subject_id=payload.subject_id,
        unit_number=payload.unit_number,
        document_ids=valid_doc_ids,
        difficulty=payload.difficulty,
        quiz_type=payload.quiz_type,
        num_questions=payload.num_questions,
    )
    quiz = db.get(Quiz, summary.quiz_id)
    assert quiz is not None
    return _serialize_quiz(db, quiz, warning_message=summary.warning_message)


@router.get("", response_model=list[QuizDetailResponse], summary="List quizzes created for authenticated user")
def list_quizzes(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[QuizDetailResponse]:
    quizzes = db.query(Quiz).filter(Quiz.user_id == current_user.id).order_by(Quiz.created_at.desc()).all()
    return [_serialize_quiz(db, q) for q in quizzes]


@router.get("/{quiz_id}", response_model=QuizDetailResponse, summary="Get a user-owned quiz with questions")
def get_quiz(
    quiz_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> QuizDetailResponse:
    quiz = db.get(Quiz, quiz_id)
    if quiz is None or quiz.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Quiz not found.")
    return _serialize_quiz(db, quiz)


@router.post(
    "/{quiz_id}/submit",
    response_model=QuizSubmitResponse,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 35))],
    summary="Submit quiz answers -> ProgressTrackingAgent + parallel StudyPlanner & QuizGen recalibration",
)
def submit_quiz(
    quiz_id: str,
    payload: QuizSubmitRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> QuizSubmitResponse:
    quiz = db.get(Quiz, quiz_id)
    if quiz is None or quiz.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Quiz not found.")

    subject_id = None
    if quiz.topic_id:
        top = db.get(SyllabusTopic, quiz.topic_id)
        if top:
            syl = db.get(Syllabus, top.syllabus_id)
            if syl:
                subject_id = syl.subject_id

    thread_id = f"assess_{uuid.uuid4().hex[:14]}"
    res = invoke_studymate_workflow(
        initial_state={
            "user_id": current_user.id,
            "thread_id": thread_id,
            "workflow_type": "assessment_feedback",
            "subject_id": subject_id,
            "quiz_id": quiz_id,
            "submitted_answers": payload.answers,
            "daily_hours": payload.daily_hours,
            "hop_count": 0,
            "max_hops": 10,
            "agent_trace": [],
            "inter_agent_messages": [],
        },
        thread_id=thread_id,
        db=db,
        vector_store=get_vector_store(request),
        checkpoint_db_path=get_checkpoint_db_path(request),
    )
    st = res["state"]
    if st.get("error_message") and not st.get("mastery_event", {}).get("attempt_id"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=st["error_message"])

    mev = st["mastery_event"]
    qs = db.query(QuizQuestion).filter(QuizQuestion.quiz_id == quiz_id).all()
    graded_by_id = {g["question_id"]: g for g in (mev.get("graded_items") or []) if isinstance(g, dict)}
    q_feedback = []
    for q in qs:
        g_raw = graded_by_id.get(q.id)
        if g_raw is not None:
            q_feedback.append(QuizQuestionFeedback(**g_raw))
        else:
            outcome = grade_question_response(q, payload.answers.get(q.id, ""))
            q_feedback.append(
                QuizQuestionFeedback(
                    question_id=outcome.question_id,
                    question_text=outcome.question_text,
                    user_answer=outcome.user_answer,
                    correct_answer=outcome.correct_answer,
                    is_correct=outcome.is_correct,
                    points_earned=outcome.points_earned,
                    feedback_note=outcome.feedback_note,
                    explanation=outcome.explanation,
                    source_citation=outcome.source_citation,
                )
            )
    return QuizSubmitResponse(
        attempt_id=mev["attempt_id"],
        quiz_id=quiz_id,
        score_pct=mev["score_pct"],
        mastery_status=mev["mastery_status"],
        mastery_score=mev.get("mastery_score"),
        recommended_difficulty=mev["recommended_difficulty"],
        requires_replan=bool(mev["requires_replan"]),
        is_cold_start=bool(mev["is_cold_start"]),
        plan_updated=bool(st.get("plan_updated", False)),
        next_quiz=st.get("generated_quiz"),
        question_results=q_feedback,
        inter_agent_messages=st.get("inter_agent_messages") or [],
        agent_trace=st.get("agent_trace") or [],
    )
