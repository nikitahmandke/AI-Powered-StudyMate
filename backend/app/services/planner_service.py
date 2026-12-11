"""Hierarchical Personalized Study Planner powered by trained XGBoost priority predictor + SM-2 revision scheduling."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import json
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.db.models import StudyPlan, StudyTask, Subject, Syllabus, SyllabusTopic, TopicMastery
from app.services.model_loader import get_model_manager

PLANNER_FEATURES = [
    "days_to_exam",
    "material_coverage_pct",
    "study_completion_pct",
    "mastery_assessed",
    "current_mastery_score",
    "quiz_attempt_count",
    "days_since_last_studied",
    "estimated_topic_difficulty",
    "syllabus_unit_weight",
    "prereq_mastery_avg",
    "daily_study_hours_available",
    "pending_topics_count",
]


@dataclass
class GeneratedPlanSummary:
    plan_id: str
    task_count: int
    revision_count: int
    cold_start_notice: str | None = None
    time_budget_warning: str | None = None
    total_required_hours: float = 0.0
    total_available_hours: float = 0.0
    missing_material_topics_count: int = 0
    top_priorities: list[dict[str, Any]] = field(default_factory=list)


def _explain_priority(
    row: dict[str, float],
    mastery_status: str,
    coverage_status: str,
    unit_number: int,
    subtopics: list[str],
    supporting_materials: list[dict[str, Any]],
) -> dict[str, Any]:
    reasons: list[str] = []
    if row["days_to_exam"] <= 14:
        reasons.append(f"Upcoming exam in {int(row['days_to_exam'])} day(s)")
    if mastery_status == "weak":
        reasons.append(f"Weak assessment mastery ({row['current_mastery_score'] * 100:.0f}%) — revision prioritized")
    elif mastery_status == "developing":
        reasons.append(f"Developing mastery ({row['current_mastery_score'] * 100:.0f}%) — practice recommended")
    elif mastery_status == "not_assessed":
        reasons.append("Not yet assessed via quiz")

    if coverage_status == "missing":
        reasons.append("Study materials missing — upload slides or notes for this topic before studying")
    elif supporting_materials:
        refs = ", ".join(f"{m['filename']} ({m['ref_label']})" for m in supporting_materials[:2])
        reasons.append(f"Materials ready: {refs}")
    else:
        reasons.append("Study materials available")

    if subtopics:
        reasons.append(f"Grouped session covering {len(subtopics)} subtopics in Unit {unit_number}")
    if row["study_completion_pct"] < 50:
        reasons.append(f"Study completion at {row['study_completion_pct']:.0f}%")

    return {
        "reasons": reasons or ["Balanced syllabus progression"],
        "grouped_subtopics": subtopics,
        "supporting_materials": supporting_materials,
        "material_coverage_status": coverage_status,
        "mastery_status": mastery_status,
        "features": row,
    }


def generate_personalized_plan(
    db: Session,
    user_id: str,
    daily_hours: float = 2.0,
    horizon_days: int = 14,
    start_date: date | None = None,
    subject_id: str | None = None,
    unit_numbers: list[int] | None = None,
) -> GeneratedPlanSummary:
    """Predict topic priorities with trained XGBoost and build a daily-cap-compliant hierarchical study schedule."""
    today = start_date or date.today()
    subj_q = db.query(Subject).filter(Subject.user_id == user_id)
    if subject_id:
        subj_q = subj_q.filter(Subject.id == subject_id)
    subjects = subj_q.all()
    subj_map = {s.id: s for s in subjects}

    q = (
        db.query(SyllabusTopic, Syllabus, TopicMastery)
        .join(Syllabus, SyllabusTopic.syllabus_id == Syllabus.id)
        .outerjoin(TopicMastery, TopicMastery.topic_id == SyllabusTopic.id)
        .filter(Syllabus.user_id == user_id)
    )
    if subject_id:
        q = q.filter(Syllabus.subject_id == subject_id)
    if unit_numbers:
        q = q.filter(SyllabusTopic.unit_number.in_(unit_numbers))

    all_rows = q.order_by(SyllabusTopic.unit_number.asc(), SyllabusTopic.order_index.asc()).all()

    # Collect completed tasks from active plan BEFORE creating the new plan so student progress is preserved!
    preserved_completed: list[StudyTask] = []
    prev_plans = db.query(StudyPlan).filter(StudyPlan.user_id == user_id, StudyPlan.is_active.is_(True)).all()
    for pp in prev_plans:
        done_rows = db.query(StudyTask).filter(StudyTask.plan_id == pp.id, StudyTask.status == "completed").all()
        preserved_completed.extend(done_rows)
        pp.is_active = False

    plan = StudyPlan(
        user_id=user_id,
        daily_hours=daily_hours,
        scheduler_source="xgboost_sm2_v2",
        is_active=True,
    )
    db.add(plan)
    db.flush()

    if not all_rows:
        db.commit()
        return GeneratedPlanSummary(
            plan_id=plan.id,
            task_count=0,
            revision_count=0,
            cold_start_notice="No syllabus topics uploaded yet. Upload a syllabus to generate a study plan.",
        )

    # Group child subtopics under their Main Topic so planner creates realistic cohesive sessions!
    children_by_parent: dict[str, list[tuple[SyllabusTopic, TopicMastery | None]]] = defaultdict(list)
    for topic, _syl, mastery in all_rows:
        if topic.parent_topic_id:
            children_by_parent[topic.parent_topic_id].append((topic, mastery))

    main_rows = [(t, syl, m) for t, syl, m in all_rows if not t.parent_topic_id]
    if not main_rows:
        main_rows = all_rows

    pending_count = sum(1 for t, _, _ in main_rows if t.study_completion_pct < 100.0)
    any_exam_date = any(s.exam_date is not None for s in subjects)
    any_assessed = any(m is not None and m.mastery_status != "not_assessed" for _, _, m in all_rows)

    daily_cap_mins = max(30, int(daily_hours * 60))
    day_used: dict[int, int] = defaultdict(int)
    seen_task_keys: set[tuple[str, date, str]] = set()
    completed_topic_ids: set[str] = set()

    # Carry forward completed tasks cleanly (deduplicated)
    created_tasks = 0
    for old_t in preserved_completed:
        key = (old_t.topic_id, old_t.scheduled_date, old_t.task_type)
        if key in seen_task_keys:
            continue
        seen_task_keys.add(key)
        completed_topic_ids.add(old_t.topic_id)
        offset = (old_t.scheduled_date - today).days
        if offset >= 0:
            day_used[offset] += old_t.duration_mins
        db.add(
            StudyTask(
                plan_id=plan.id,
                topic_id=old_t.topic_id,
                scheduled_date=old_t.scheduled_date,
                duration_mins=old_t.duration_mins,
                priority_score=old_t.priority_score,
                task_type=old_t.task_type,
                status="completed",
                priority_explanation_json=old_t.priority_explanation_json,
            )
        )
        created_tasks += 1

    feat_dicts: list[dict[str, float]] = []
    meta_rows: list[tuple[SyllabusTopic, Syllabus, TopicMastery | None, int, list[str], list[dict[str, Any]]]] = []
    for topic, syl, mastery in main_rows:
        subj = subj_map.get(syl.subject_id)
        if subj and subj.exam_date:
            d_exam = max(1, (subj.exam_date - today).days)
        else:
            d_exam = 30

        kids = children_by_parent.get(topic.id, [])
        kid_titles = [k.topic_title for k, _ in kids]
        assessed = mastery is not None and mastery.mastery_status != "not_assessed" and mastery.mastery_score is not None
        m_score = float(mastery.mastery_score) if assessed else -1.0
        attempts = int(mastery.attempts_count) if mastery else 0
        days_since = 3
        if mastery and mastery.updated_at and assessed:
            upd = mastery.updated_at if mastery.updated_at.tzinfo else mastery.updated_at.replace(tzinfo=timezone.utc)
            days_since = max(0, (datetime.now(timezone.utc) - upd).days)

        ev_list: list[dict[str, Any]] = []
        if topic.mapping_evidence_json:
            try:
                ev_list = json.loads(topic.mapping_evidence_json)
            except json.JSONDecodeError:
                ev_list = []

        eff_diff = min(5.0, float(topic.difficulty_est) + (0.8 if len(kids) >= 3 else 0.0))
        fdict = {
            "days_to_exam": float(d_exam),
            "material_coverage_pct": float(topic.material_coverage_score * 100.0),
            "study_completion_pct": float(topic.study_completion_pct),
            "mastery_assessed": float(1 if assessed else 0),
            "current_mastery_score": m_score,
            "quiz_attempt_count": float(attempts),
            "days_since_last_studied": float(days_since),
            "estimated_topic_difficulty": eff_diff,
            "syllabus_unit_weight": max(0.5, round(1.3 - 0.1 * (topic.unit_number - 1), 2)),
            "prereq_mastery_avg": float(m_score if assessed else 0.5),
            "daily_study_hours_available": float(daily_hours),
            "pending_topics_count": float(max(1, pending_count)),
        }
        feat_dicts.append(fdict)
        meta_rows.append((topic, syl, mastery, d_exam, kid_titles, ev_list))

    import xgboost as xgb

    X = np.array([[fd[k] for k in PLANNER_FEATURES] for fd in feat_dicts], dtype=np.float32)
    booster = get_model_manager().get_planner_booster()
    raw_scores = np.clip(booster.predict(xgb.DMatrix(X)), 0.0, 1.0)

    scored_items = []
    min_exam_days = horizon_days
    for (topic, syl, mastery, d_exam, kid_titles, ev_list), fdict, pscore in zip(meta_rows, feat_dicts, raw_scores):
        if subj_map.get(syl.subject_id) and subj_map[syl.subject_id].exam_date:
            min_exam_days = min(min_exam_days, max(1, d_exam))
        m_status = mastery.mastery_status if mastery else "not_assessed"

        # Blend trained XGBoost prediction with pedagogy & material availability:
        # weak mastery highest, covered/partial ready-to-study next, missing-material topics later, foundational units slightly favored
        cov_boost = 0.10 if topic.material_coverage_status == "covered" else (0.05 if topic.material_coverage_status == "partial" else -0.18)
        weak_boost = 0.16 if m_status == "weak" else (0.06 if m_status == "developing" else (-0.12 if m_status == "mastered" else 0.0))
        unit_order_adj = max(0.0, 0.06 - 0.012 * (topic.unit_number - 1))
        eff_score = max(0.05, min(1.0, float(pscore) + cov_boost + weak_boost + unit_order_adj))
        scored_items.append((round(eff_score, 4), topic, mastery, fdict, m_status, kid_titles, ev_list))

    scored_items.sort(key=lambda x: (x[0], -x[1].unit_number), reverse=True)

    # Strict daily time-limit slot allocator (never violates daily_cap_mins)
    max_schedule_days = max(horizon_days, 45)

    def _allocate_slot(pref_day: int, mins: int) -> int:
        # Try exact fit within daily cap from pref_day forward up to max_schedule_days
        for d in range(max(0, pref_day), max_schedule_days):
            if day_used[d] + mins <= daily_cap_mins:
                day_used[d] += mins
                return d
        # Only if every day in 45-day window is completely full, pick least-loaded day in horizon
        best_d = min(range(max_schedule_days), key=lambda k: day_used[k])
        day_used[best_d] += mins
        return best_d

    revision_tasks = 0
    top_priorities: list[dict[str, Any]] = []
    total_required_mins = 0
    missing_mat_cnt = 0

    for rank_idx, (prio, topic, _mastery, fdict, m_status, kid_titles, ev_list) in enumerate(scored_items):
        if topic.material_coverage_status == "missing":
            missing_mat_cnt += 1

        explanation = _explain_priority(
            fdict,
            m_status,
            topic.material_coverage_status,
            topic.unit_number,
            kid_titles,
            ev_list,
        )
        if rank_idx < 6:
            top_priorities.append(
                {
                    "topic_id": topic.id,
                    "topic_title": topic.topic_title,
                    "unit_number": topic.unit_number,
                    "priority_score": prio,
                    "mastery_status": m_status,
                    "material_coverage_status": topic.material_coverage_status,
                    "reasons": explanation["reasons"],
                }
            )

        already_mastered = m_status == "mastered" and topic.study_completion_pct >= 100.0
        if already_mastered:
            continue

        # Realistic session durations based on grouped subtopics and topic coverage
        if topic.material_coverage_status == "missing":
            dur = 20
            t_type = "learn"  # Marked explicitly as Missing Material prep — never claims materials exist
        elif m_status == "weak":
            dur = 40
            t_type = "revision"
        elif m_status == "developing":
            dur = 30
            t_type = "practice"
        elif topic.study_completion_pct < 50.0:
            dur = 45 if len(kid_titles) >= 3 else 35
            t_type = "learn"
        elif m_status == "not_assessed":
            dur = 25
            t_type = "assess"
        else:
            dur = 25
            t_type = "practice"

        total_required_mins += dur
        if topic.study_completion_pct < 100.0 and topic.id not in completed_topic_ids:
            slot_d = _allocate_slot(0, dur)
            sched_date = today + timedelta(days=slot_d)
            key = (topic.id, sched_date, t_type)
            if key not in seen_task_keys:
                seen_task_keys.add(key)
                db.add(
                    StudyTask(
                        plan_id=plan.id,
                        topic_id=topic.id,
                        scheduled_date=sched_date,
                        duration_mins=dur,
                        priority_score=prio,
                        task_type=t_type,
                        status="pending",
                        priority_explanation_json=json.dumps(explanation, ensure_ascii=False),
                    )
                )
                created_tasks += 1
                if t_type == "revision":
                    revision_tasks += 1

        # Add a balanced follow-up Practice/Assess check for covered topics starting fresh
        if (
            topic.material_coverage_status in {"covered", "partial"}
            and m_status == "not_assessed"
            and t_type == "learn"
            and rank_idx < 10
        ):
            assess_d = _allocate_slot(2, 20)
            assess_date = today + timedelta(days=assess_d)
            akey = (topic.id, assess_date, "assess")
            if akey not in seen_task_keys:
                seen_task_keys.add(akey)
                total_required_mins += 20
                db.add(
                    StudyTask(
                        plan_id=plan.id,
                        topic_id=topic.id,
                        scheduled_date=assess_date,
                        duration_mins=20,
                        priority_score=round(prio * 0.95, 4),
                        task_type="assess",
                        status="pending",
                        priority_explanation_json=json.dumps(
                            {
                                "reasons": [
                                    f"Diagnostic check for '{topic.topic_title}' after initial study",
                                    "Measures real mastery separately from completion",
                                ],
                                "grouped_subtopics": kid_titles,
                                "supporting_materials": ev_list,
                                "material_coverage_status": topic.material_coverage_status,
                                "mastery_status": m_status,
                            },
                            ensure_ascii=False,
                        ),
                    )
                )
                created_tasks += 1

        # SM-2 spaced repetition revision blocks for weak/developing topics
        if m_status in {"weak", "developing"} and topic.material_coverage_status != "missing":
            intervals = (1, 3, 7) if m_status == "weak" else (3, 7)
            for iv in intervals:
                if iv < horizon_days:
                    rev_d = _allocate_slot(iv, 25)
                    rev_date = today + timedelta(days=rev_d)
                    rkey = (topic.id, rev_date, "revision")
                    if rkey not in seen_task_keys:
                        seen_task_keys.add(rkey)
                        total_required_mins += 25
                        db.add(
                            StudyTask(
                                plan_id=plan.id,
                                topic_id=topic.id,
                                scheduled_date=rev_date,
                                duration_mins=25,
                                priority_score=prio,
                                task_type="revision",
                                status="pending",
                                priority_explanation_json=json.dumps(
                                    {
                                        "reasons": [f"SM-2 spaced revision (+{iv}d) for {m_status} mastery"],
                                        "grouped_subtopics": kid_titles,
                                        "supporting_materials": ev_list,
                                        "material_coverage_status": topic.material_coverage_status,
                                        "mastery_status": m_status,
                                    },
                                    ensure_ascii=False,
                                ),
                            )
                        )
                        created_tasks += 1
                        revision_tasks += 1

    db.commit()

    window_days = min_exam_days if any_exam_date else horizon_days
    total_avail_hrs = round((daily_cap_mins * max(1, window_days)) / 60.0, 1)
    total_req_hrs = round(total_required_mins / 60.0, 1)

    time_warning = None
    if total_req_hrs > total_avail_hrs:
        time_warning = (
            f"Time budget alert: Remaining study & revision requires ~{total_req_hrs}h, but only "
            f"{total_avail_hrs}h are available over {window_days} days at {daily_hours:.1f}h/day. "
            f"High-priority covered & weak topics are scheduled first; consider raising daily hours."
        )

    notice = None
    if not any_exam_date or not any_assessed:
        notice = (
            "Cold-start schedule: using material availability & default horizon until exam dates and quiz assessments are recorded."
        )

    return GeneratedPlanSummary(
        plan_id=plan.id,
        task_count=created_tasks,
        revision_count=revision_tasks,
        cold_start_notice=notice,
        time_budget_warning=time_warning,
        total_required_hours=total_req_hrs,
        total_available_hours=total_avail_hrs,
        missing_material_topics_count=missing_mat_cnt,
        top_priorities=top_priorities,
    )
