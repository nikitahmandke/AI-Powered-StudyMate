"""Student progress overview, LangGraph AgentRun activity logs, and background job + SSE status endpoints."""

from __future__ import annotations

import csv
import json
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.deps import get_session_factory
from app.core.config import get_settings
from app.core.security import get_current_user, get_current_user_sse
from app.db.models import (
    AgentRun,
    BackgroundJob,
    FlashcardReview,
    Quiz,
    QuizAttempt,
    Syllabus,
    SyllabusTopic,
    TopicMastery,
    User,
)
from app.db.session import get_db
from app.schemas.contracts import (
    AgentRunOut,
    BackgroundJobResponse,
    ModelPerformanceResponse,
    ProgressOverviewResponse,
    SyllabusTopicDetail,
)
from app.services.job_manager import get_job_manager
from app.services.model_loader import get_model_manager

router = APIRouter(tags=["progress_agents_jobs"])


def _job_to_response(job: BackgroundJob) -> BackgroundJobResponse:
    return BackgroundJobResponse(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        progress_pct=job.progress_pct,
        current_step=job.current_step,
        thread_id=job.thread_id,
        result=json.loads(job.result_json) if job.result_json else None,
        error_message=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


@router.get(
    "/progress/overview",
    response_model=ProgressOverviewResponse,
    summary="Return strictly separated coverage, completion, and mastery dashboard overview",
)
def get_progress_overview(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ProgressOverviewResponse:
    rows = (
        db.query(SyllabusTopic, TopicMastery)
        .join(Syllabus, SyllabusTopic.syllabus_id == Syllabus.id)
        .outerjoin(TopicMastery, TopicMastery.topic_id == SyllabusTopic.id)
        .filter(Syllabus.user_id == current_user.id)
        .order_by(SyllabusTopic.unit_number.asc())
        .all()
    )

    parent_ids = {top.parent_topic_id for top, _ in rows if top.parent_topic_id}
    leaf_rows = [(top, mast) for top, mast in rows if top.id not in parent_ids]
    main_rows = [(top, mast) for top, mast in rows if not top.parent_topic_id or top.node_level == "topic"]

    topics_out: list[SyllabusTopicDetail] = []
    cov_points = 0.0
    for top, _ in leaf_rows:
        if top.material_coverage_status == "covered":
            cov_points += 1.0
        elif top.material_coverage_status == "partial":
            cov_points += 0.5

    comp_sum = sum(float(top.study_completion_pct) for top, _ in main_rows)
    assessed_scores: list[float] = []
    assessed_cnt = 0
    weak_topics: list[dict] = []
    revision_recommendations: list[dict] = []

    for top, mast in rows:
        m_status = mast.mastery_status if mast else "not_assessed"
        m_score = mast.mastery_score if mast else None
        att_cnt = mast.attempts_count if mast else 0
        if m_status != "not_assessed" and m_score is not None:
            assessed_cnt += 1
            assessed_scores.append(float(m_score))
            if m_status == "weak" or float(m_score) < 0.60:
                weak_topics.append(
                    {
                        "topic_id": top.id,
                        "unit_number": top.unit_number,
                        "topic_title": top.topic_title,
                        "mastery_score": round(float(m_score), 4),
                        "mastery_status": m_status,
                        "attempts_count": att_cnt,
                    }
                )
                revision_recommendations.append(
                    {
                        "source": "quiz_assessment",
                        "topic_id": top.id,
                        "topic_title": top.topic_title,
                        "unit_number": top.unit_number,
                        "priority": "high" if m_status == "weak" else "medium",
                        "reason": f"Quiz mastery is {round(float(m_score) * 100)}% ({m_status}). Review material & retake an easy/medium quiz.",
                    }
                )

        topics_out.append(
            SyllabusTopicDetail(
                topic_id=top.id,
                parent_topic_id=top.parent_topic_id,
                node_level=top.node_level or "topic",  # type: ignore[arg-type]
                order_index=top.order_index or 0,
                unit_number=top.unit_number,
                unit_title=top.unit_title,
                topic_title=top.topic_title,
                material_coverage_status=top.material_coverage_status,  # type: ignore[arg-type]
                material_coverage_score=top.material_coverage_score,
                study_completion_pct=top.study_completion_pct,
                mastery_status=m_status,  # type: ignore[arg-type]
                mastery_score=m_score,
                attempts_count=att_cnt,
                is_cold_start=(att_cnt < 3),
            )
        )

    # Smart Revision spaced-repetition flags (advisory revision only — never treated as quiz mastery)
    fc_reviews = db.query(FlashcardReview).filter(FlashcardReview.user_id == current_user.id).all()
    flagged_fc = [r for r in fc_reviews if r.confidence_label == "needs_revision"]
    known_fc = [r for r in fc_reviews if r.confidence_label == "known"]
    seen_rec_topics = {r["topic_id"] for r in revision_recommendations if r.get("topic_id")}
    topic_by_id = {top.id: top for top, _ in rows}
    for r in flagged_fc[:6]:
        if r.topic_id and r.topic_id not in seen_rec_topics and r.topic_id in topic_by_id:
            t = topic_by_id[r.topic_id]
            seen_rec_topics.add(r.topic_id)
            revision_recommendations.append(
                {
                    "source": "smart_revision_flashcards",
                    "topic_id": t.id,
                    "topic_title": t.topic_title,
                    "unit_number": t.unit_number,
                    "priority": "medium",
                    "reason": "Flashcard marked 'Needs Revision'. Revise concepts and assess with a short quiz.",
                }
            )

    leaf_total = len(leaf_rows)
    main_total = len(main_rows)
    attempts = (
        db.query(QuizAttempt, Quiz, SyllabusTopic)
        .join(Quiz, QuizAttempt.quiz_id == Quiz.id)
        .outerjoin(SyllabusTopic, Quiz.topic_id == SyllabusTopic.id)
        .filter(QuizAttempt.user_id == current_user.id)
        .order_by(QuizAttempt.submitted_at.desc())
        .limit(12)
        .all()
    )
    recent_attempts = [
        {
            "attempt_id": a.id,
            "quiz_id": a.quiz_id,
            "topic_id": q.topic_id,
            "topic_title": top.topic_title if top else "Unit / General Assessment",
            "quiz_type": q.quiz_type,
            "difficulty": q.difficulty,
            "score_pct": a.score_pct,
            "submitted_at": a.submitted_at.isoformat(),
        }
        for a, q, top in attempts
    ]

    overall_mastery_pct = (
        round((sum(assessed_scores) / len(assessed_scores)) * 100.0, 2) if assessed_scores else None
    )

    return ProgressOverviewResponse(
        user_id=current_user.id,
        overall_material_coverage_pct=round((cov_points / leaf_total) * 100.0, 2) if leaf_total else 0.0,
        overall_study_completion_pct=round(comp_sum / main_total, 2) if main_total else 0.0,
        overall_mastery_pct=overall_mastery_pct,
        assessed_topics_count=assessed_cnt,
        total_topics_count=len(rows),
        flashcards_needs_revision_count=len(flagged_fc),
        flashcards_known_count=len(known_fc),
        weak_topics=weak_topics,
        revision_recommendations=revision_recommendations,
        recent_attempts=recent_attempts,
        topics=topics_out,
    )


@router.get("/agents/runs", response_model=list[AgentRunOut], summary="Inspect LangGraph agent activity logs")
def list_agent_runs(
    thread_id: str | None = Query(default=None),
    workflow_type: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[AgentRunOut]:
    q = db.query(AgentRun).filter(AgentRun.user_id == current_user.id)
    if thread_id:
        q = q.filter(AgentRun.thread_id == thread_id)
    if workflow_type:
        q = q.filter(AgentRun.workflow_type == workflow_type)
    runs = q.order_by(AgentRun.created_at.desc()).limit(limit).all()
    return [
        AgentRunOut(
            id=r.id,
            thread_id=r.thread_id,
            workflow_type=r.workflow_type,
            agent_name=r.agent_name,
            status=r.status,
            details=json.loads(r.trace_json) if r.trace_json else {},
            latency_ms=r.latency_ms,
            created_at=r.created_at,
        )
        for r in runs
    ]


@router.get("/jobs", response_model=list[BackgroundJobResponse], summary="List user's background tasks")
def list_jobs(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[BackgroundJobResponse]:
    jobs = (
        db.query(BackgroundJob)
        .filter(BackgroundJob.user_id == current_user.id)
        .order_by(BackgroundJob.created_at.desc())
        .limit(50)
        .all()
    )
    return [_job_to_response(j) for j in jobs]


@router.get("/jobs/{job_id}", response_model=BackgroundJobResponse, summary="Get persistent background job status")
def get_job_status(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BackgroundJobResponse:
    job = db.get(BackgroundJob, job_id)
    if job is None or job.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Background job not found.")
    return _job_to_response(job)


@router.post("/jobs/{job_id}/cancel", response_model=BackgroundJobResponse, summary="Cancel a queued or running background job")
def cancel_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BackgroundJobResponse:
    try:
        job = get_job_manager().request_cancel(db, current_user.id, job_id)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return _job_to_response(job)


@router.post("/jobs/{job_id}/retry", response_model=BackgroundJobResponse, summary="Retry a failed or cancelled ingestion or media transcription job")
def retry_job(
    job_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BackgroundJobResponse:
    import uuid
    from app.api.deps import get_checkpoint_db_path, get_vector_store_factory

    job = db.get(BackgroundJob, job_id)
    if job is None or job.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Background job not found.")
    if job.job_type not in {"media_transcription", "ingestion"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Retry is not supported for this job type.")
    res = json.loads(job.result_json) if job.result_json else {}
    rp = res.get("retry_params")
    if not rp:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Missing retry parameters on job record.")
    if job.job_type == "ingestion":
        new_thread = f"ingest_{uuid.uuid4().hex[:14]}"
        initial_state = {
            "user_id": current_user.id,
            "thread_id": new_thread,
            "workflow_type": "ingestion",
            "file_path": rp.get("file_path"),
            "original_filename": rp.get("original_filename"),
            "document_id": rp.get("document_id"),
            "subject_id": rp.get("subject_id"),
            "syllabus_id": rp.get("syllabus_id"),
            "prefer_handwritten": bool(rp.get("prefer_handwritten", False)),
            "ocr_mode": str(rp.get("ocr_mode") or "fast"),
            "page_start": rp.get("page_start"),
            "page_end": rp.get("page_end"),
            "auto_generate_quiz": bool(rp.get("auto_generate_quiz", False)),
            "daily_hours": float(rp.get("daily_hours", 2.0)),
            "hop_count": 0,
            "max_hops": 10,
            "agent_trace": [],
            "inter_agent_messages": [],
        }
        new_job = get_job_manager().submit_ingestion_job(
            db=db,
            user_id=current_user.id,
            initial_state=initial_state,
            thread_id=new_thread,
            session_factory=get_session_factory(request),
            vector_store_factory=get_vector_store_factory(request),
            checkpoint_db_path=get_checkpoint_db_path(request),
        )
        return _job_to_response(new_job)

    new_job = get_job_manager().submit_transcription_job(
        db=db,
        user_id=current_user.id,
        media_path=rp["media_path"],
        original_filename=rp["original_filename"],
        doc_format=rp["doc_format"],
        subject_id=rp.get("subject_id"),
        syllabus_id=rp.get("syllabus_id"),
        model_size=rp.get("model_size", "base"),
        language=rp.get("language"),
        extract_video_slides=bool(rp.get("extract_video_slides", False)),
        daily_hours=float(rp.get("daily_hours", 2.0)),
        session_factory=get_session_factory(request),
        vector_store_factory=get_vector_store_factory(request),
        checkpoint_db_path=get_checkpoint_db_path(request),
        storage_dir=rp.get("storage_dir"),
    )
    return _job_to_response(new_job)


@router.get("/jobs/{job_id}/events", summary="Stream real-time Server-Sent Events (SSE) for a background job")
def stream_job_events(
    job_id: str,
    request: Request,
    current_user: User = Depends(get_current_user_sse),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    job = db.get(BackgroundJob, job_id)
    if job is None or job.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Background job not found.")

    gen = get_job_manager().stream_sse_events(
        job_id=job_id,
        user_id=current_user.id,
        session_factory=get_session_factory(request),
    )
    return StreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get(
    "/models/performance",
    response_model=ModelPerformanceResponse,
    summary="Return real trained model metrics, baseline comparisons, and training loss logs from manifest",
)
def get_model_performance(
    _current_user: User = Depends(get_current_user),
) -> ModelPerformanceResponse:
    manifest = get_model_manager().get_manifest()
    logs_dir = get_settings().ml_data_root / "logs"
    loss_curves: dict[str, list[dict]] = {}
    curve_files = {
        "B_classifier": "module_b_distilbert_full_log.csv",
        "CDH_embeddings": "module_cdh_bge_full_log.csv",
        "F_quiz_gen": "module_fh_quiz_gen_full_log.csv",
        "H_rag_qa": "module_fh_rag_qa_full_log.csv",
        "G_progress_xgb": "module_g_progress_full_log.csv",
    }
    for key, fname in curve_files.items():
        p = logs_dir / fname
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                pts = []
                for row in reader:
                    parsed: dict = {}
                    for k, v in row.items():
                        try:
                            parsed[k] = float(v) if v not in ("", None) else None
                        except ValueError:
                            parsed[k] = v
                    pts.append(parsed)
                loss_curves[key] = pts
    return ModelPerformanceResponse(
        selected_models=manifest.get("selected_models", {}),
        all_eval_reports=manifest.get("all_eval_reports", []),
        loss_curves=loss_curves,
    )
