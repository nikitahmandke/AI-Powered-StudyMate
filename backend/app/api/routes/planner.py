"""Personalized study planner and study task completion endpoints."""

from __future__ import annotations

from datetime import date
import json
import uuid
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.agents.graph import invoke_studymate_workflow
from app.api.deps import get_checkpoint_db_path, get_vector_store
from app.core.rate_limit import rate_limit_dependency
from app.core.security import get_current_user
from app.db.models import StudyPlan, StudyTask, Subject, Syllabus, SyllabusTopic, TopicMastery, User
from app.db.session import get_db
from app.schemas.contracts import ReplanRequest, StudyPlanResponse, StudyTaskOut
from app.services.progress_service import mark_study_task_completed

router = APIRouter(prefix="/plans", tags=["planner"])


def _build_plan_response(
    db: Session,
    user_id: str,
    cold_start_notice: str | None = None,
    plan_summary: dict | None = None,
) -> StudyPlanResponse:
    plan = (
        db.query(StudyPlan)
        .filter(StudyPlan.user_id == user_id, StudyPlan.is_active.is_(True))
        .order_by(StudyPlan.generated_at.desc())
        .first()
    )
    if plan is None:
        return StudyPlanResponse(
            plan_id=None,
            cold_start_notice=cold_start_notice or "No study plan generated yet. Upload a syllabus and trigger replan.",
            tasks=[],
        )

    rows = (
        db.query(StudyTask, SyllabusTopic, Syllabus, Subject, TopicMastery)
        .join(SyllabusTopic, StudyTask.topic_id == SyllabusTopic.id)
        .join(Syllabus, SyllabusTopic.syllabus_id == Syllabus.id)
        .join(Subject, Syllabus.subject_id == Subject.id)
        .outerjoin(TopicMastery, TopicMastery.topic_id == SyllabusTopic.id)
        .filter(StudyTask.plan_id == plan.id)
        .order_by(StudyTask.scheduled_date.asc(), StudyTask.priority_score.desc())
        .all()
    )

    tasks_out: list[StudyTaskOut] = []
    pending_mins = 0
    missing_topics: set[str] = set()
    exam_dates: list[date] = []

    for t, top, _syl, subj, mast in rows:
        if subj.exam_date:
            exam_dates.append(subj.exam_date)
        expl = json.loads(t.priority_explanation_json) if t.priority_explanation_json else {}
        supp = expl.get("supporting_materials")
        if supp is None and top.mapping_evidence_json:
            try:
                supp = json.loads(top.mapping_evidence_json)
            except json.JSONDecodeError:
                supp = []
        grouped = expl.get("grouped_subtopics") or []

        if t.status != "completed":
            pending_mins += t.duration_mins
        if top.material_coverage_status == "missing":
            missing_topics.add(top.id)

        tasks_out.append(
            StudyTaskOut(
                id=t.id,
                topic_id=t.topic_id,
                topic_title=top.topic_title,
                unit_number=top.unit_number,
                unit_title=top.unit_title,
                subject_id=subj.id,
                subject_name=subj.name,
                subject_code=subj.code,
                scheduled_date=t.scheduled_date,
                duration_mins=t.duration_mins,
                priority_score=t.priority_score,
                task_type=t.task_type,
                status=t.status,
                material_coverage_status=top.material_coverage_status,
                mastery_status=mast.mastery_status if mast else "not_assessed",
                supporting_materials=supp or [],
                grouped_subtopics=grouped,
                priority_explanation=expl,
            )
        )

    ps = plan_summary or {}
    req_hrs = float(ps.get("total_required_hours", round(pending_mins / 60.0, 1)))
    if "total_available_hours" in ps:
        avail_hrs = float(ps["total_available_hours"])
    else:
        win = 14
        if exam_dates:
            nearest = min(exam_dates)
            win = max(1, min(60, (nearest - date.today()).days))
        avail_hrs = round(plan.daily_hours * win, 1)

    budget_warn = ps.get("time_budget_warning")
    if budget_warn is None and req_hrs > avail_hrs:
        budget_warn = (
            f"Time budget alert: Remaining schedule requires ~{req_hrs}h vs {avail_hrs}h available "
            f"at {plan.daily_hours:.1f}h/day."
        )

    return StudyPlanResponse(
        plan_id=plan.id,
        daily_hours=plan.daily_hours,
        scheduler_source=plan.scheduler_source,
        cold_start_notice=cold_start_notice,
        time_budget_warning=budget_warn,
        total_required_hours=req_hrs,
        total_available_hours=avail_hrs,
        missing_material_topics_count=int(ps.get("missing_material_topics_count", len(missing_topics))),
        tasks=tasks_out,
    )


@router.get("/active", response_model=StudyPlanResponse, summary="Return active personalized study schedule")
def get_active_plan(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StudyPlanResponse:
    return _build_plan_response(db, current_user.id)


@router.post(
    "/replan",
    response_model=StudyPlanResponse,
    dependencies=[Depends(rate_limit_dependency("ai_heavy", 30))],
    summary="Run PersonalizedStudyPlannerAgent via LangGraph to regenerate hierarchical prioritized schedule",
)
def trigger_replan(
    payload: ReplanRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StudyPlanResponse:
    if payload.subject_id:
        subj = db.get(Subject, payload.subject_id)
        if subj is None or subj.user_id != current_user.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Subject not found.")
        if payload.exam_date is not None:
            subj.exam_date = payload.exam_date
            db.commit()

    thread_id = f"replan_{uuid.uuid4().hex[:14]}"
    res = invoke_studymate_workflow(
        initial_state={
            "user_id": current_user.id,
            "thread_id": thread_id,
            "workflow_type": "manual_replan",
            "subject_id": payload.subject_id,
            "daily_hours": payload.daily_hours,
            "horizon_days": payload.horizon_days,
            "unit_numbers": payload.unit_numbers,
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
    ps = res["state"].get("plan_summary") or {}
    return _build_plan_response(db, current_user.id, cold_start_notice=ps.get("cold_start_notice"), plan_summary=ps)


@router.patch(
    "/tasks/{task_id}/complete",
    summary="Mark a study task completed (updates study_completion_pct only, never mastery_score)",
)
def complete_study_task(
    task_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, float | str]:
    try:
        new_pct = mark_study_task_completed(db, user_id=current_user.id, task_id=task_id)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Study task not found.") from exc
    return {"task_id": task_id, "status": "completed", "study_completion_pct": new_pct}
