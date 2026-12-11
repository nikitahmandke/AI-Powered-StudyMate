"""Phase 1 smoke tests: configuration, SQLite WAL, ChromaDB isolation, LangGraph, FastAPI."""

from pathlib import Path
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from app.agents.graph import build_studymate_graph
from app.core.config import get_settings
from app.db.chroma_client import StudyMateVectorStore
from app.db.models import SyllabusTopic, TopicMastery, User
from app.db.session import SessionLocal, check_sqlite_wal, init_db
from app.main import create_app


def test_environment_paths_avoid_c_drive():
    settings = get_settings()
    assert str(settings.ml_data_root).upper().startswith("D:")
    assert str(settings.ml_cache_root).upper().startswith("D:")
    assert str(settings.sqlite_db_path).upper().startswith("E:")


def test_sqlite_wal_and_schema_tables():
    init_db()
    mode = check_sqlite_wal()
    assert mode.lower() == "wal"

    from app.db.session import engine
    tables = set(inspect(engine).get_table_names())
    expected = {
        "users",
        "subjects",
        "syllabi",
        "syllabus_topics",
        "documents",
        "document_chunks",
        "duplicate_groups",
        "topic_mappings",
        "study_plans",
        "study_tasks",
        "quizzes",
        "quiz_questions",
        "quiz_attempts",
        "topic_mastery",
        "chat_sessions",
        "chat_messages",
        "agent_runs",
        "model_registry",
    }
    assert expected.issubset(tables)


def test_mastery_starts_unknown_not_assessed():
    init_db()
    db = SessionLocal()
    try:
        cols = {c.name for c in TopicMastery.__table__.columns}
        assert "mastery_status" in cols
        assert "mastery_score" in cols
        assert TopicMastery.__table__.c.mastery_score.nullable is True
        topic_cols = {c.name for c in SyllabusTopic.__table__.columns}
        assert "material_coverage_score" in topic_cols
        assert "study_completion_pct" in topic_cols
    finally:
        db.close()


def test_chromadb_tenant_isolation(tmp_path: Path):
    store = StudyMateVectorStore(persist_dir=tmp_path / "chroma_test")
    vec_a = [0.1] * 16
    vec_b = [0.2] * 16
    store.upsert_chunks(
        ids=["c1", "c2"],
        embeddings=[vec_a, vec_b],
        documents=["DAA dynamic programming notes", "CN TCP congestion control"],
        metadatas=[
            {
                "user_id": "user_1",
                "doc_id": "doc_1",
                "subject_id": "sub_daa",
                "material_type": "notes",
                "doc_format": "pdf",
                "source_filename": "daa.pdf",
                "ref_label": "p. 1",
                "chunk_idx": 0,
                "content_hash": "hash1",
            },
            {
                "user_id": "user_2",
                "doc_id": "doc_2",
                "subject_id": "sub_cn",
                "material_type": "slides",
                "doc_format": "pptx",
                "source_filename": "cn.pptx",
                "ref_label": "Slide 3",
                "chunk_idx": 0,
                "content_hash": "hash2",
            },
        ],
    )
    res = store.query_user_chunks(user_id="user_1", query_embedding=vec_b, n_results=5)
    assert res["ids"] == [["c1"]]


def test_langgraph_5_agent_flows(tmp_path: Path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.db.models import Base

    db_path = tmp_path / "smoke_agents.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    graph = build_studymate_graph()
    compiled_nodes = set(graph.get_graph().nodes)
    assert {
        "material_extract_dup",
        "dup_confirm_hitl",
        "material_index",
        "syllabus_mapping_agent",
        "study_planner_agent",
        "quiz_generation_agent",
        "progress_tracking_agent",
    }.issubset(compiled_nodes)

    with Session() as db:
        db.add(User(id="smoke_u1", email="smoke1@example.com", password_hash="x", full_name="Smoke User 1"))
        db.commit()

        # Manual replan executes PersonalizedStudyPlannerAgent without fake stubs
        out1 = graph.invoke(
            {
                "user_id": "smoke_u1",
                "thread_id": "smoke_t1",
                "workflow_type": "manual_replan",
                "hop_count": 0,
                "max_hops": 10,
                "agent_trace": [],
                "inter_agent_messages": [],
            },
            config={"configurable": {"db": db}},
        )
        assert out1["plan_updated"] is True
        assert [step["agent"] for step in out1["agent_trace"]] == ["PersonalizedStudyPlannerAgent"]
        assert out1["hop_count"] == 1

        # Bounded error recovery when required assessment input is missing
        out2 = graph.invoke(
            {
                "user_id": "smoke_u1",
                "thread_id": "smoke_t2",
                "workflow_type": "assessment_feedback",
                "hop_count": 0,
                "max_hops": 10,
                "agent_trace": [],
                "inter_agent_messages": [],
            },
            config={"configurable": {"db": db}},
        )
        assert out2["error_message"]
        assert out2["agent_trace"][0]["agent"] == "ProgressTrackingAgent"
        assert out2["agent_trace"][0]["decision"] == "error_recovered"
        assert out2["hop_count"] == 1
    engine.dispose()


def test_langgraph_sqlite_checkpointer(tmp_path: Path):
    from langgraph.checkpoint.sqlite import SqliteSaver
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.db.models import Base

    db_path = tmp_path / "smoke_ckpt_app.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    ckpt_db = tmp_path / "langgraph_ckpt.db"
    with Session() as db, SqliteSaver.from_conn_string(str(ckpt_db)) as saver:
        db.add(User(id="smoke_u2", email="smoke2@example.com", password_hash="x", full_name="Smoke User 2"))
        db.commit()
        graph = build_studymate_graph(checkpointer=saver)
        config = {"configurable": {"thread_id": "persist_t1", "db": db}}
        graph.invoke(
            {
                "user_id": "smoke_u2",
                "thread_id": "persist_t1",
                "workflow_type": "manual_replan",
                "hop_count": 0,
                "max_hops": 10,
                "agent_trace": [],
                "inter_agent_messages": [],
            },
            config=config,
        )
        snapshot = graph.get_state({"configurable": {"thread_id": "persist_t1"}})
        assert snapshot.values["plan_updated"] is True
        assert len(snapshot.values["agent_trace"]) == 1
    engine.dispose()


def test_fastapi_health_endpoint():
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database_backend"] == "sqlite"
        assert body["sqlite_journal_mode"].lower() == "wal"
        assert body["tesseract_available"] is True
