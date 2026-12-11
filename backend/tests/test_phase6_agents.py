"""Phase 6 integration tests: 5-agent LangGraph orchestration, HITL interrupts, planning, quiz, progress, and safety."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents.graph import invoke_studymate_workflow, resume_studymate_workflow
from app.db.chroma_client import StudyMateVectorStore
from app.db.models import (
    AgentRun,
    Base,
    Document,
    Quiz,
    QuizQuestion,
    StudyTask,
    Subject,
    SyllabusTopic,
    TopicMastery,
    User,
)
from app.services.progress_service import mark_study_task_completed
from app.services.syllabus_service import create_syllabus_for_subject


@pytest.fixture()
def phase6_env(tmp_path: Path):
    db_path = tmp_path / "phase6_test.db"
    ckpt_db = str(tmp_path / "phase6_ckpt.db")
    chroma_dir = tmp_path / "chroma_phase6"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    vstore = StudyMateVectorStore(persist_dir=chroma_dir)

    u1 = User(id="p6_user_1", email="alice_os@example.com", password_hash="x", full_name="Alice OS")
    u2 = User(id="p6_user_2", email="bob_other@example.com", password_hash="x", full_name="Bob Other")
    subj = Subject(id="p6_subj_os", user_id=u1.id, code="OS", name="Operating Systems", exam_date=date.today() + timedelta(days=7))
    db.add_all([u1, u2, subj])
    db.commit()

    syllabus_text = (
        "UNIT 1: Deadlocks and Synchronization\n"
        "Deadlock Characterization, Coffman Conditions, Resource Allocation Graph, Banker's Algorithm\n"
        "UNIT 2: Virtual Memory Management\n"
        "Demand Paging, Page Fault Handling, Belady's Anomaly and Thrashing\n"
    )
    syllabus = create_syllabus_for_subject(
        db=db,
        user_id=u1.id,
        subject_id=subj.id,
        source_filename="os_syllabus.txt",
        raw_text=syllabus_text,
    )

    note1 = tmp_path / "os_deadlocks.txt"
    note1.write_text(
        "Operating Systems Deadlock Notes\n\n"
        "A deadlock occurs when processes wait forever for resources held by other processes.\n"
        "The four Coffman conditions for deadlock are Mutual Exclusion, Hold and Wait, No Preemption, "
        "and Circular Wait. All four must hold simultaneously for a deadlock to arise.\n\n"
        "Banker's Algorithm checks resource allocation safety before granting requests by simulating "
        "remaining Need vectors against Available work arrays to find a safe execution sequence.\n",
        encoding="utf-8",
    )

    try:
        yield {
            "db": db,
            "vstore": vstore,
            "ckpt_db": ckpt_db,
            "tmp_path": tmp_path,
            "u1": u1,
            "u2": u2,
            "subj": subj,
            "syllabus": syllabus,
            "note1": note1,
        }
    finally:
        db.close()
        engine.dispose()


def test_full_ingestion_planning_quiz_and_assessment_feedback_loop(phase6_env):
    db = phase6_env["db"]
    vstore = phase6_env["vstore"]
    ckpt_db = phase6_env["ckpt_db"]
    u1 = phase6_env["u1"]
    subj = phase6_env["subj"]
    syllabus = phase6_env["syllabus"]
    note1 = phase6_env["note1"]

    # Step 1: Full ingestion workflow -> MaterialOrg -> SyllabusMapping -> StudyPlanner -> QuizGen
    res1 = invoke_studymate_workflow(
        initial_state={
            "user_id": u1.id,
            "thread_id": "p6_ingest_1",
            "workflow_type": "ingestion",
            "file_path": str(note1),
            "original_filename": "os_deadlocks.txt",
            "subject_id": subj.id,
            "syllabus_id": syllabus.id,
            "daily_hours": 3.0,
            "auto_generate_quiz": True,
            "hop_count": 0,
            "max_hops": 10,
            "agent_trace": [],
            "inter_agent_messages": [],
        },
        thread_id="p6_ingest_1",
        db=db,
        vector_store=vstore,
        checkpoint_db_path=ckpt_db,
    )
    assert res1["interrupted"] is False
    st1 = res1["state"]
    assert st1.get("error_message") is None
    trace_agents = [t["agent"] for t in st1["agent_trace"]]
    assert trace_agents == [
        "IntelligentMaterialOrganizationAgent",
        "IntelligentMaterialOrganizationAgent",
        "SyllabusMappingAgent",
        "PersonalizedStudyPlannerAgent",
        "QuizGenerationAgent",
    ]
    assert st1["plan_updated"] is True
    assert st1["plan_summary"]["task_count"] >= 1
    assert st1["generated_quiz"]["question_count"] >= 1
    quiz_id = st1["generated_quiz"]["quiz_id"]

    # Check genuine agent-to-agent messages & DB AgentRun activity logs
    msg_types = {m["type"] for m in st1["inter_agent_messages"]}
    assert "TopicCoverageEvent" in msg_types
    assert "DiagnosticQuizRequest" in msg_types
    runs = db.query(AgentRun).filter(AgentRun.user_id == u1.id, AgentRun.thread_id == "p6_ingest_1").all()
    assert len(runs) >= 4

    # Strict metric separation check before any quiz attempt: coverage > 0, completion == 0, mastery untouched
    db.refresh(syllabus)
    assert syllabus.material_coverage_pct > 0
    topics = db.query(SyllabusTopic).filter(SyllabusTopic.syllabus_id == syllabus.id).all()
    assert any(t.material_coverage_status in {"covered", "partial"} and t.material_coverage_score > 0 for t in topics)
    assert all(t.study_completion_pct == 0.0 for t in topics)
    masteries = db.query(TopicMastery).filter(TopicMastery.user_id == u1.id).all()
    assert len(masteries) == len(topics)
    assert all(m.mastery_status == "not_assessed" and m.mastery_score is None and m.attempts_count == 0 for m in masteries)

    # Step 2: Submit WRONG answers -> ProgressTrackingAgent -> fans out to BOTH StudyPlanner & QuizGen
    quiz_obj = db.get(Quiz, quiz_id)
    assert quiz_obj is not None
    questions = db.query(QuizQuestion).filter(QuizQuestion.quiz_id == quiz_id).all()
    wrong_answers = {q.id: "__definitely_wrong_answer__" for q in questions}

    res2 = invoke_studymate_workflow(
        initial_state={
            "user_id": u1.id,
            "thread_id": "p6_assess_1",
            "workflow_type": "assessment_feedback",
            "subject_id": subj.id,
            "quiz_id": quiz_id,
            "submitted_answers": wrong_answers,
            "daily_hours": 3.0,
            "hop_count": 0,
            "max_hops": 10,
            "agent_trace": [],
            "inter_agent_messages": [],
        },
        thread_id="p6_assess_1",
        db=db,
        vector_store=vstore,
        checkpoint_db_path=ckpt_db,
    )
    assert res2["interrupted"] is False
    st2 = res2["state"]
    assert st2.get("error_message") is None
    assert st2["mastery_event"]["score_pct"] == 0.0
    assert st2["mastery_event"]["mastery_status"] == "weak"
    assert st2["mastery_event"]["requires_replan"] is True
    assert st2["mastery_event"]["recommended_difficulty"] == "easy"
    assert st2["mastery_event"]["is_cold_start"] is True

    # Parallel fan-out ran ProgressTrackingAgent + PersonalizedStudyPlannerAgent + QuizGenerationAgent
    agents2 = {t["agent"] for t in st2["agent_trace"]}
    assert agents2 == {"ProgressTrackingAgent", "PersonalizedStudyPlannerAgent", "QuizGenerationAgent"}
    assert st2["hop_count"] == 3
    assert st2["plan_updated"] is True
    assert st2["plan_summary"]["revision_count"] >= 1
    assert st2["generated_quiz"]["difficulty"] == "easy"
    assert st2["generated_quiz"]["quiz_id"] != quiz_id

    msg_types2 = {m["type"] for m in st2["inter_agent_messages"]}
    assert {"MasteryDifficultySignal", "WeakTopicReplanSignal"}.issubset(msg_types2)

    # Step 3: Verify completing a StudyTask updates study_completion_pct separately from mastery_score
    mastery_row = db.query(TopicMastery).filter(TopicMastery.user_id == u1.id, TopicMastery.topic_id == quiz_obj.topic_id).first()
    assert mastery_row is not None
    score_before = mastery_row.mastery_score
    topic_tasks = (
        db.query(StudyTask)
        .filter(StudyTask.plan_id == st2["plan_summary"]["plan_id"], StudyTask.topic_id == quiz_obj.topic_id)
        .all()
    )
    assert len(topic_tasks) >= 1
    for t in topic_tasks:
        pct = mark_study_task_completed(db, user_id=u1.id, task_id=t.id)
    assert pct > 0.0
    db.refresh(mastery_row)
    assert mastery_row.mastery_score == score_before


def test_duplicate_hitl_discard_and_keep_workflows(phase6_env):
    db = phase6_env["db"]
    vstore = phase6_env["vstore"]
    ckpt_db = phase6_env["ckpt_db"]
    u1 = phase6_env["u1"]
    subj = phase6_env["subj"]
    syllabus = phase6_env["syllabus"]
    note1 = phase6_env["note1"]
    tmp_path = phase6_env["tmp_path"]

    # Ingest original document
    first = invoke_studymate_workflow(
        initial_state={
            "user_id": u1.id,
            "thread_id": "p6_dup_orig",
            "workflow_type": "ingestion",
            "file_path": str(note1),
            "subject_id": subj.id,
            "syllabus_id": syllabus.id,
            "hop_count": 0,
            "max_hops": 10,
            "agent_trace": [],
            "inter_agent_messages": [],
        },
        thread_id="p6_dup_orig",
        db=db,
        vector_store=vstore,
        checkpoint_db_path=ckpt_db,
    )
    assert first["interrupted"] is False

    # Upload exact duplicate -> must pause for HITL confirmation
    dup_copy = tmp_path / "os_deadlocks_copy.txt"
    dup_copy.write_text(note1.read_text(encoding="utf-8"), encoding="utf-8")

    paused_discard = invoke_studymate_workflow(
        initial_state={
            "user_id": u1.id,
            "thread_id": "p6_dup_discard",
            "workflow_type": "ingestion",
            "file_path": str(dup_copy),
            "subject_id": subj.id,
            "syllabus_id": syllabus.id,
            "hop_count": 0,
            "max_hops": 10,
            "agent_trace": [],
            "inter_agent_messages": [],
        },
        thread_id="p6_dup_discard",
        db=db,
        vector_store=vstore,
        checkpoint_db_path=ckpt_db,
    )
    assert paused_discard["interrupted"] is True
    assert paused_discard["next_nodes"] == ["dup_confirm_hitl"]

    resumed_discard = resume_studymate_workflow(
        thread_id="p6_dup_discard",
        decision="discard",
        db=db,
        vector_store=vstore,
        checkpoint_db_path=ckpt_db,
    )
    assert resumed_discard["interrupted"] is False
    st_disc = resumed_discard["state"]
    assert st_disc["duplicate_result"]["user_decision"] == "discard"
    discarded_doc = db.get(Document, st_disc["document_id"])
    assert discarded_doc is not None
    assert discarded_doc.status == "discarded"
    assert not any(t["agent"] == "SyllabusMappingAgent" for t in st_disc["agent_trace"])

    # Now upload duplicate again and choose "keep" -> continues to indexing and syllabus mapping
    paused_keep = invoke_studymate_workflow(
        initial_state={
            "user_id": u1.id,
            "thread_id": "p6_dup_keep",
            "workflow_type": "ingestion",
            "file_path": str(dup_copy),
            "subject_id": subj.id,
            "syllabus_id": syllabus.id,
            "hop_count": 0,
            "max_hops": 10,
            "agent_trace": [],
            "inter_agent_messages": [],
        },
        thread_id="p6_dup_keep",
        db=db,
        vector_store=vstore,
        checkpoint_db_path=ckpt_db,
    )
    assert paused_keep["interrupted"] is True

    resumed_keep = resume_studymate_workflow(
        thread_id="p6_dup_keep",
        decision="keep",
        db=db,
        vector_store=vstore,
        checkpoint_db_path=ckpt_db,
    )
    assert resumed_keep["interrupted"] is False
    st_keep = resumed_keep["state"]
    assert st_keep["duplicate_result"]["user_decision"] == "keep"
    assert any(t["agent"] == "SyllabusMappingAgent" for t in st_keep["agent_trace"])


def test_bounded_hops_error_recovery_and_user_isolation(phase6_env):
    db = phase6_env["db"]
    vstore = phase6_env["vstore"]
    ckpt_db = phase6_env["ckpt_db"]
    u1 = phase6_env["u1"]
    u2 = phase6_env["u2"]
    subj = phase6_env["subj"]
    syllabus = phase6_env["syllabus"]
    note1 = phase6_env["note1"]

    # 1. Missing file triggers clean error recovery and logs AgentRun status='failed' or 'error_recovered'
    err_res = invoke_studymate_workflow(
        initial_state={
            "user_id": u1.id,
            "thread_id": "p6_err_missing",
            "workflow_type": "ingestion",
            "file_path": str(phase6_env["tmp_path"] / "missing_file.pdf"),
            "hop_count": 0,
            "max_hops": 10,
            "agent_trace": [],
            "inter_agent_messages": [],
        },
        thread_id="p6_err_missing",
        db=db,
        vector_store=vstore,
        checkpoint_db_path=ckpt_db,
    )
    assert err_res["interrupted"] is False
    assert err_res["state"]["error_message"]
    assert err_res["state"]["hop_count"] == 1

    # 2. Bounded max_hops=1 stops after material_extract_dup without calling material_index or syllabus_mapping_agent
    bounded = invoke_studymate_workflow(
        initial_state={
            "user_id": u1.id,
            "thread_id": "p6_bounded",
            "workflow_type": "ingestion",
            "file_path": str(note1),
            "subject_id": subj.id,
            "syllabus_id": syllabus.id,
            "hop_count": 0,
            "max_hops": 1,
            "agent_trace": [],
            "inter_agent_messages": [],
        },
        thread_id="p6_bounded",
        db=db,
        vector_store=vstore,
        checkpoint_db_path=ckpt_db,
    )
    assert bounded["state"]["hop_count"] == 1
    assert len(bounded["state"]["agent_trace"]) == 1

    # 3. Cross-user isolation: user_2 cannot submit/grade a quiz owned by user_1
    q_u1 = Quiz(user_id=u1.id, topic_id=None, difficulty="easy", quiz_type="mcq")
    db.add(q_u1)
    db.flush()
    db.add(
        QuizQuestion(
            quiz_id=q_u1.id,
            question_text="Q?",
            options_json='["A","B","C","D"]',
            correct_answer="A",
            explanation="Grounded in notes.",
            source_citation="os_deadlocks.txt [Page 1]",
            grounding_verified=True,
        )
    )
    db.commit()

    iso_res = invoke_studymate_workflow(
        initial_state={
            "user_id": u2.id,
            "thread_id": "p6_iso_quiz",
            "workflow_type": "assessment_feedback",
            "quiz_id": q_u1.id,
            "submitted_answers": {},
            "hop_count": 0,
            "max_hops": 10,
            "agent_trace": [],
            "inter_agent_messages": [],
        },
        thread_id="p6_iso_quiz",
        db=db,
        vector_store=vstore,
        checkpoint_db_path=ckpt_db,
    )
    assert "unauthorized" in (iso_res["state"].get("error_message") or "").lower()
    assert iso_res["state"]["agent_trace"][0]["decision"] == "error_recovered"
