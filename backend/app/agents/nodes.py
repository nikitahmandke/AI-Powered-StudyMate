"""Collaborating LangGraph agent node implementations with HITL, error recovery, and AgentRun logging."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from sqlalchemy.orm import Session

from app.agents.state import StudyMateState
from app.db.chroma_client import StudyMateVectorStore
from app.db.models import AgentRun, Document, DocumentChunk, DuplicateGroup, Syllabus
from app.db.session import SessionLocal
from app.services.duplicate_service import check_exact_duplicate, detect_semantic_duplicates
from app.services.embedding_service import embed_texts, index_document_chunks
from app.services.ingestion_pipeline import ingest_local_document
from app.services.planner_service import generate_personalized_plan
from app.services.progress_service import evaluate_quiz_submission
from app.services.quiz_service import generate_topic_quiz
from app.services.syllabus_service import identify_subject_and_unit, map_syllabus_coverage

_SHARED_DB_LOCK = threading.Lock()


def _get_runtime_deps(config: RunnableConfig) -> tuple[Session, StudyMateVectorStore, bool]:
    cfg = config.get("configurable", {}) if config else {}
    db = cfg.get("db")
    owns_db = False
    if db is None:
        db = SessionLocal()
        owns_db = True
    vstore = cfg.get("vector_store") or StudyMateVectorStore()
    return db, vstore, owns_db


def _log_agent_run(
    db: Session,
    state: StudyMateState,
    agent_name: str,
    status: str,
    details: dict[str, Any],
    latency_ms: int,
) -> None:
    user_id = state.get("user_id", "")
    thread_id = state.get("thread_id", "unknown")
    if not user_id:
        return
    try:
        db.add(
            AgentRun(
                user_id=user_id,
                thread_id=thread_id,
                workflow_type=state.get("workflow_type", "ingestion"),
                agent_name=agent_name,
                status=status,
                trace_json=json.dumps(details, default=str),
                latency_ms=latency_ms,
            )
        )
        db.commit()
    except Exception:
        db.rollback()


def material_extract_dup_node(state: StudyMateState, config: RunnableConfig) -> dict[str, Any]:
    """Agent 1a: Validate, extract, classify, and check exact/semantic duplicates."""
    t0 = time.perf_counter()
    db, vstore, owns_db = _get_runtime_deps(config)
    user_id = state["user_id"]

    try:
        with _SHARED_DB_LOCK:
            doc_id = state.get("document_id")
            if not doc_id:
                if not state.get("file_path"):
                    raise ValueError("file_path or document_id is required for ingestion.")
                ing = ingest_local_document(
                    db=db,
                    user_id=user_id,
                    file_path=Path(state["file_path"]),
                    original_filename=state.get("original_filename"),
                    subject_id=state.get("subject_id"),
                    prefer_handwritten=bool(state.get("prefer_handwritten", False)),
                    ocr_mode=str(state.get("ocr_mode") or "fast"),
                    page_start=state.get("page_start"),
                    page_end=state.get("page_end"),
                )
                if ing.status == "failed":
                    lat = int((time.perf_counter() - t0) * 1000)
                    _log_agent_run(db, state, "IntelligentMaterialOrganizationAgent", "failed", {"error": ing.error_message}, lat)
                    return {
                        "hop_count": 1,
                        "document_id": ing.document_id,
                        "duplicate_result": {"status": "none", "user_decision": "discard"},
                        "error_message": ing.error_message,
                        "agent_trace": [{"agent": "IntelligentMaterialOrganizationAgent", "decision": "failed", "error": ing.error_message}],
                    }
                doc_id = ing.document_id
                org_res = {
                    "status": ing.status,
                    "doc_format": ing.doc_format,
                    "chunk_count": ing.chunk_count,
                    "ocr_used": ing.ocr_used,
                    "distilbert_subject": ing.classification.predicted_subject if ing.classification else None,
                    "distilbert_conf": ing.classification.confidence if ing.classification else 0.0,
                }
            else:
                org_res = state.get("organization_result") or {"status": "extracted"}

            doc = db.get(Document, doc_id)
            if doc is None or doc.user_id != user_id:
                raise PermissionError("Unauthorized or missing document.")

            chunks = db.query(DocumentChunk).filter_by(document_id=doc.id, user_id=user_id).order_by(DocumentChunk.chunk_index).all()
            chunk_texts = [c.text_content for c in chunks]
            chunk_ids = [c.id for c in chunks]

            exact_doc = check_exact_duplicate(db, user_id, doc.sha256_hash, exclude_doc_id=doc.id)
            if exact_doc is not None:
                db.add(
                    DuplicateGroup(
                        user_id=user_id,
                        primary_doc_id=exact_doc.id,
                        duplicate_doc_id=doc.id,
                        dup_type="exact",
                        similarity_score=1.0,
                        resolution="pending",
                    )
                )
                doc.status = "awaiting_dup_confirm"
                db.commit()
                dup_res = {
                    "status": "exact",
                    "matched_doc_ids": [exact_doc.id],
                    "matched_filenames": [exact_doc.original_filename],
                    "max_similarity": 1.0,
                }
            else:
                embs = embed_texts(chunk_texts)
                sem = detect_semantic_duplicates(db, vstore, user_id, doc.id, chunk_texts, candidate_embeddings=embs)
                dup_res = {
                    "status": sem.status,
                    "matched_doc_ids": [m.existing_doc_id for m in sem.matches],
                    "matched_filenames": [m.existing_filename for m in sem.matches],
                    "max_similarity": sem.matches[0].similarity_score if sem.matches else 0.0,
                }
                if sem.status in {"semantic", "partial"}:
                    doc.status = "awaiting_dup_confirm"
                    db.commit()

            lat = int((time.perf_counter() - t0) * 1000)
            _log_agent_run(db, state, "IntelligentMaterialOrganizationAgent", "checked_duplicates", {"doc_id": doc.id, "dup": dup_res}, lat)

        return {
            "hop_count": 1,
            "document_id": doc.id,
            "chunk_ids": chunk_ids,
            "duplicate_result": dup_res,
            "organization_result": org_res,
            "agent_trace": [{"agent": "IntelligentMaterialOrganizationAgent", "decision": f"dup_check:{dup_res['status']}"}],
        }
    except Exception as exc:
        lat = int((time.perf_counter() - t0) * 1000)
        _log_agent_run(db, state, "IntelligentMaterialOrganizationAgent", "error_recovered", {"error": str(exc)}, lat)
        return {
            "hop_count": 1,
            "error_message": str(exc),
            "duplicate_result": {"status": "none", "user_decision": "discard"},
            "agent_trace": [{"agent": "IntelligentMaterialOrganizationAgent", "decision": "error_recovered", "error": str(exc)}],
        }
    finally:
        if owns_db:
            db.close()


def dup_confirm_hitl_node(state: StudyMateState, config: RunnableConfig) -> dict[str, Any]:
    """Agent 1b: Pause via LangGraph interrupt() for human duplicate resolution (keep/merge/discard)."""
    t0 = time.perf_counter()
    db, _vstore, owns_db = _get_runtime_deps(config)
    user_id = state["user_id"]
    doc_id = state["document_id"]
    dup_res = dict(state.get("duplicate_result") or {})

    resume_payload = interrupt(
        {
            "type": "duplicate_confirmation",
            "document_id": doc_id,
            "dup_type": dup_res.get("status"),
            "matched_doc_ids": dup_res.get("matched_doc_ids", []),
            "matched_filenames": dup_res.get("matched_filenames", []),
            "max_similarity": dup_res.get("max_similarity", 0.0),
        }
    )
    decision = (resume_payload or {}).get("decision", "keep")
    dup_res["user_decision"] = decision

    try:
        with _SHARED_DB_LOCK:
            db.query(DuplicateGroup).filter_by(user_id=user_id, duplicate_doc_id=doc_id).update({"resolution": decision})
            doc = db.get(Document, doc_id)
            if doc and decision == "discard":
                doc.status = "discarded"
            db.commit()
            lat = int((time.perf_counter() - t0) * 1000)
            _log_agent_run(db, state, "IntelligentMaterialOrganizationAgent", f"hitl_{decision}", dup_res, lat)
    finally:
        if owns_db:
            db.close()

    return {
        "hop_count": 1,
        "duplicate_result": dup_res,
        "agent_trace": [{"agent": "IntelligentMaterialOrganizationAgent", "decision": f"hitl_{decision}"}],
    }


def material_index_node(state: StudyMateState, config: RunnableConfig) -> dict[str, Any]:
    """Agent 1c: Index confirmed chunks into ChromaDB, refine subject/unit dynamically, and notify Syllabus Agent."""
    t0 = time.perf_counter()
    db, vstore, owns_db = _get_runtime_deps(config)
    user_id = state["user_id"]
    doc_id = state["document_id"]

    try:
        with _SHARED_DB_LOCK:
            doc = db.get(Document, doc_id)
            if doc is None or doc.user_id != user_id:
                raise PermissionError("Unauthorized or missing document.")
            chunks = db.query(DocumentChunk).filter_by(document_id=doc.id, user_id=user_id).order_by(DocumentChunk.chunk_index).all()
            idx_info = index_document_chunks(db, vstore, doc.id, user_id)

            subj_id = doc.subject_id or state.get("subject_id")
            org_res = dict(state.get("organization_result") or {})
            if subj_id is None and chunks:
                matched = identify_subject_and_unit(db, user_id, "\n".join(c.text_content for c in chunks[:3]))
                if matched.get("subject_id") and matched.get("similarity", 0.0) >= 0.35:
                    subj_id = matched["subject_id"]
                    doc.subject_id = subj_id
                    db.commit()
                org_res["dynamic_subject_match"] = matched

            lat = int((time.perf_counter() - t0) * 1000)
            _log_agent_run(db, state, "IntelligentMaterialOrganizationAgent", "indexed", {"doc_id": doc.id, "chunks": idx_info["indexed_chunks"]}, lat)

        return {
            "hop_count": 1,
            "subject_id": subj_id,
            "organization_result": org_res,
            "inter_agent_messages": [
                {
                    "from": "IntelligentMaterialOrganizationAgent",
                    "to": "SyllabusMappingAgent",
                    "type": "MaterialIndexedEvent",
                    "document_id": doc.id,
                    "subject_id": subj_id,
                    "indexed_chunks": idx_info["indexed_chunks"],
                }
            ],
            "agent_trace": [{"agent": "IntelligentMaterialOrganizationAgent", "decision": "indexed", "indexed_chunks": idx_info["indexed_chunks"]}],
        }
    except Exception as exc:
        lat = int((time.perf_counter() - t0) * 1000)
        _log_agent_run(db, state, "IntelligentMaterialOrganizationAgent", "error_recovered", {"error": str(exc)}, lat)
        return {
            "hop_count": 1,
            "error_message": str(exc),
            "agent_trace": [{"agent": "IntelligentMaterialOrganizationAgent", "decision": "error_recovered", "error": str(exc)}],
        }
    finally:
        if owns_db:
            db.close()


def syllabus_mapping_node(state: StudyMateState, config: RunnableConfig) -> dict[str, Any]:
    """Agent 2: Map indexed chunks to arbitrary user syllabi and emit TopicCoverageEvent."""
    t0 = time.perf_counter()
    db, vstore, owns_db = _get_runtime_deps(config)
    user_id = state["user_id"]

    try:
        with _SHARED_DB_LOCK:
            syl_id = state.get("syllabus_id")
            subj_id = state.get("subject_id")

            q = db.query(Syllabus).filter(Syllabus.user_id == user_id)
            if syl_id:
                q = q.filter(Syllabus.id == syl_id)
            elif subj_id:
                q = q.filter(Syllabus.subject_id == subj_id)
            syllabi = q.all()
            if not syllabi:
                syllabi = db.query(Syllabus).filter(Syllabus.user_id == user_id).all()

            if not syllabi:
                cov_event = {"syllabus_id": None, "previous_coverage_pct": 0.0, "new_coverage_pct": 0.0, "unlocked_topic_ids": []}
                lat = int((time.perf_counter() - t0) * 1000)
                _log_agent_run(db, state, "SyllabusMappingAgent", "no_syllabus_found", cov_event, lat)
                return {
                    "hop_count": 1,
                    "coverage_event": cov_event,
                    "agent_trace": [{"agent": "SyllabusMappingAgent", "decision": "no_syllabus_found"}],
                }

            prev_pct = float(syllabi[0].material_coverage_pct)
            report = map_syllabus_coverage(db, vstore, user_id, syllabi[0].id)
            unlocked = [t["topic_id"] for t in report.topics if t["coverage_status"] in {"covered", "partial"}]
            missing = [t["topic_id"] for t in report.topics if t["coverage_status"] == "missing"]

            cov_event = {
                "syllabus_id": report.syllabus_id,
                "previous_coverage_pct": prev_pct,
                "new_coverage_pct": report.material_coverage_pct,
                "unlocked_topic_ids": unlocked,
                "missing_topic_ids": missing,
            }
            delta = abs(report.material_coverage_pct - prev_pct)
            msgs = []
            if delta >= 5.0 or unlocked:
                msgs.append({"from": "SyllabusMappingAgent", "to": "PersonalizedStudyPlannerAgent", "type": "TopicCoverageEvent", **cov_event})

            lat = int((time.perf_counter() - t0) * 1000)
            _log_agent_run(db, state, "SyllabusMappingAgent", "completed", cov_event, lat)

        return {
            "hop_count": 1,
            "coverage_event": cov_event,
            "inter_agent_messages": msgs,
            "agent_trace": [{"agent": "SyllabusMappingAgent", "decision": "coverage_updated", "coverage_pct": report.material_coverage_pct}],
        }
    except Exception as exc:
        lat = int((time.perf_counter() - t0) * 1000)
        _log_agent_run(db, state, "SyllabusMappingAgent", "error_recovered", {"error": str(exc)}, lat)
        return {
            "hop_count": 1,
            "error_message": str(exc),
            "coverage_event": {"previous_coverage_pct": 0.0, "new_coverage_pct": 0.0},
            "agent_trace": [{"agent": "SyllabusMappingAgent", "decision": "error_recovered", "error": str(exc)}],
        }
    finally:
        if owns_db:
            db.close()


def study_planner_node(state: StudyMateState, config: RunnableConfig) -> dict[str, Any]:
    """Agent 3: Build/reprioritize adaptive study & SM-2 revision schedule via trained XGBoost."""
    t0 = time.perf_counter()
    db, _vstore, owns_db = _get_runtime_deps(config)
    user_id = state["user_id"]

    try:
        with _SHARED_DB_LOCK:
            daily_hours = float(state.get("daily_hours", 2.0))
            horizon_days = int(state.get("horizon_days", 14))
            unit_nums = state.get("unit_numbers")
            plan_sum = generate_personalized_plan(
                db,
                user_id=user_id,
                daily_hours=daily_hours,
                horizon_days=horizon_days,
                subject_id=state.get("subject_id") if state.get("workflow_type") == "manual_replan" else None,
                unit_numbers=unit_nums,
            )
            plan_dict = {
                "plan_id": plan_sum.plan_id,
                "task_count": plan_sum.task_count,
                "revision_count": plan_sum.revision_count,
                "cold_start_notice": plan_sum.cold_start_notice,
                "time_budget_warning": plan_sum.time_budget_warning,
                "total_required_hours": plan_sum.total_required_hours,
                "total_available_hours": plan_sum.total_available_hours,
                "missing_material_topics_count": plan_sum.missing_material_topics_count,
                "top_priorities": plan_sum.top_priorities,
            }

            msgs: list[dict[str, Any]] = []
            extra: dict[str, Any] = {}
            if state.get("auto_generate_quiz") and state.get("workflow_type") != "assessment_feedback" and plan_sum.top_priorities:
                top_covered = next(
                    (p for p in plan_sum.top_priorities if p["material_coverage_status"] in {"covered", "partial"}),
                    None,
                )
                if top_covered:
                    req = {
                        "topic_id": top_covered["topic_id"],
                        "difficulty": "easy" if top_covered["mastery_status"] in {"weak", "not_assessed"} else "medium",
                        "quiz_type": "mcq",
                        "num_questions": 2,
                    }
                    extra["quiz_request"] = req
                    msgs.append({"from": "PersonalizedStudyPlannerAgent", "to": "QuizGenerationAgent", "type": "DiagnosticQuizRequest", **req})

            lat = int((time.perf_counter() - t0) * 1000)
            _log_agent_run(db, state, "PersonalizedStudyPlannerAgent", "completed", plan_dict, lat)

        return {
            "hop_count": 1,
            "plan_updated": True,
            "plan_summary": plan_dict,
            **extra,
            "inter_agent_messages": msgs,
            "agent_trace": [{"agent": "PersonalizedStudyPlannerAgent", "decision": "schedule_reprioritized", "task_count": plan_sum.task_count, "revision_count": plan_sum.revision_count}],
        }
    except Exception as exc:
        lat = int((time.perf_counter() - t0) * 1000)
        _log_agent_run(db, state, "PersonalizedStudyPlannerAgent", "error_recovered", {"error": str(exc)}, lat)
        return {
            "hop_count": 1,
            "plan_updated": False,
            "error_message": str(exc),
            "agent_trace": [{"agent": "PersonalizedStudyPlannerAgent", "decision": "error_recovered", "error": str(exc)}],
        }
    finally:
        if owns_db:
            db.close()


def progress_tracking_node(state: StudyMateState, config: RunnableConfig) -> dict[str, Any]:
    """Agent 5: Evaluate quiz attempt with Stage-1 XGBoost and signal Planner + Quiz agents."""
    t0 = time.perf_counter()
    db, _vstore, owns_db = _get_runtime_deps(config)
    user_id = state["user_id"]

    try:
        with _SHARED_DB_LOCK:
            quiz_id = state.get("quiz_id")
            answers = state.get("submitted_answers") or {}
            if not quiz_id:
                raise ValueError("quiz_id is required for assessment_feedback workflow.")

            eval_res = evaluate_quiz_submission(db, user_id=user_id, quiz_id=quiz_id, submitted_answers=answers)
            mastery_ev = {
                "attempt_id": eval_res.attempt_id,
                "score_pct": eval_res.score_pct,
                "topic_id": eval_res.topic_id,
                "mastery_status": eval_res.mastery_status,
                "mastery_score": eval_res.mastery_score,
                "recommended_difficulty": eval_res.recommended_difficulty,
                "requires_replan": eval_res.requires_replan,
                "is_cold_start": eval_res.is_cold_start,
                "graded_items": [
                    {
                        "question_id": g.question_id,
                        "question_text": g.question_text,
                        "user_answer": g.user_answer,
                        "correct_answer": g.correct_answer,
                        "is_correct": g.is_correct,
                        "points_earned": g.points_earned,
                        "feedback_note": g.feedback_note,
                        "explanation": g.explanation,
                        "source_citation": g.source_citation,
                    }
                    for g in eval_res.graded_items
                ],
            }
            msgs = [
                {
                    "from": "ProgressTrackingAgent",
                    "to": "QuizGenerationAgent",
                    "type": "MasteryDifficultySignal",
                    "topic_id": eval_res.topic_id,
                    "recommended_difficulty": eval_res.recommended_difficulty,
                }
            ]
            if eval_res.requires_replan or eval_res.mastery_status == "weak":
                msgs.append(
                    {
                        "from": "ProgressTrackingAgent",
                        "to": "PersonalizedStudyPlannerAgent",
                        "type": "WeakTopicReplanSignal",
                        "topic_id": eval_res.topic_id,
                        "mastery_status": eval_res.mastery_status,
                        "mastery_score": eval_res.mastery_score,
                    }
                )
            quiz_req = {
                "topic_id": eval_res.topic_id,
                "difficulty": eval_res.recommended_difficulty,
                "quiz_type": "mcq",
                "num_questions": 2,
            }
            lat = int((time.perf_counter() - t0) * 1000)
            _log_agent_run(db, state, "ProgressTrackingAgent", "completed", mastery_ev, lat)

        return {
            "hop_count": 1,
            "mastery_event": mastery_ev,
            "quiz_request": quiz_req,
            "inter_agent_messages": msgs,
            "agent_trace": [{"agent": "ProgressTrackingAgent", "decision": eval_res.mastery_status, "score_pct": eval_res.score_pct, "mastery_score": eval_res.mastery_score}],
        }
    except Exception as exc:
        lat = int((time.perf_counter() - t0) * 1000)
        _log_agent_run(db, state, "ProgressTrackingAgent", "error_recovered", {"error": str(exc)}, lat)
        return {
            "hop_count": 1,
            "error_message": str(exc),
            "mastery_event": {"mastery_status": "not_assessed", "requires_replan": False, "recommended_difficulty": "medium"},
            "agent_trace": [{"agent": "ProgressTrackingAgent", "decision": "error_recovered", "error": str(exc)}],
        }
    finally:
        if owns_db:
            db.close()


def quiz_generation_node(state: StudyMateState, config: RunnableConfig) -> dict[str, Any]:
    """Agent 4: Generate difficulty-calibrated grounded quizzes/flashcards via FLAN-T5 quiz_gen LoRA."""
    t0 = time.perf_counter()
    db, vstore, owns_db = _get_runtime_deps(config)
    user_id = state["user_id"]

    try:
        with _SHARED_DB_LOCK:
            req = state.get("quiz_request") or {}
            mastery = state.get("mastery_event") or {}
            topic_id = req.get("topic_id") or mastery.get("topic_id")
            difficulty = req.get("difficulty") or mastery.get("recommended_difficulty", "medium")
            quiz_type = req.get("quiz_type", "mcq")
            num_questions = int(req.get("num_questions", 2))

            gen = generate_topic_quiz(
                db=db,
                vector_store=vstore,
                user_id=user_id,
                topic_id=topic_id,
                subject_id=state.get("subject_id"),
                difficulty=difficulty,
                quiz_type=quiz_type,
                num_questions=num_questions,
            )
            gen_dict = {
                "quiz_id": gen.quiz_id,
                "topic_id": gen.topic_id,
                "difficulty": gen.difficulty,
                "quiz_type": gen.quiz_type,
                "question_count": gen.question_count,
                "fallback_used_count": gen.fallback_used_count,
            }
            lat = int((time.perf_counter() - t0) * 1000)
            _log_agent_run(db, state, "QuizGenerationAgent", "completed", gen_dict, lat)

        return {
            "hop_count": 1,
            "generated_quiz": gen_dict,
            "agent_trace": [{"agent": "QuizGenerationAgent", "decision": f"generated_{quiz_type}_{difficulty}", "question_count": gen.question_count}],
        }
    except Exception as exc:
        lat = int((time.perf_counter() - t0) * 1000)
        _log_agent_run(db, state, "QuizGenerationAgent", "error_recovered", {"error": str(exc)}, lat)
        return {
            "hop_count": 1,
            "error_message": str(exc),
            "agent_trace": [{"agent": "QuizGenerationAgent", "decision": "error_recovered", "error": str(exc)}],
        }
    finally:
        if owns_db:
            db.close()
