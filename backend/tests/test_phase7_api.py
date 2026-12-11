"""Phase 7 integration tests: FastAPI endpoints, JWT auth, rate limiting, SSE jobs, concurrency, and isolation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.rate_limit import get_rate_limiter
from app.db.chroma_client import StudyMateVectorStore
from app.db.models import Base, User
from app.db.session import get_db
from app.main import create_app
from app.services.quiz_service import generate_topic_quiz
from app.services.rag_service import ABSTAIN_MSG, answer_grounded_question


@pytest.fixture()
def api_client(tmp_path: Path):
    db_path = tmp_path / "phase7_api.db"
    ckpt_db = str(tmp_path / "phase7_ckpt.db")
    chroma_dir = tmp_path / "phase7_chroma"
    upload_dir = tmp_path / "phase7_uploads"

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    app = create_app()
    vstore = StudyMateVectorStore(persist_dir=chroma_dir)
    app.state.session_factory = TestingSession
    app.state.vector_store = vstore
    app.state.checkpoint_db_path = ckpt_db
    app.state.upload_dir = upload_dir
    get_rate_limiter().reset()

    def _override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app) as client:
        yield {
            "client": client,
            "app": app,
            "Session": TestingSession,
            "vstore": vstore,
        }

    engine.dispose()


def _parse_last_sse_payload(raw_text: str) -> dict:
    events: list[dict] = []
    for block in raw_text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    assert events, f"No SSE data events found in: {raw_text!r}"
    return events[-1]


def test_swagger_auth_logout_and_rate_limiting(api_client):
    client: TestClient = api_client["client"]
    app = api_client["app"]
    Session = api_client["Session"]

    # Swagger & Health
    assert client.get("/health").status_code == 200
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    assert "/api/v1/auth/register" in paths
    assert "/api/v1/documents/upload" in paths
    assert "/api/v1/rag/ask" in paths
    assert "/api/v1/jobs/{job_id}/events" in paths
    assert client.get("/docs").status_code == 200

    # Register user + check bcrypt hash (never plaintext)
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "Alice@Example.com", "password": "StrongPassword123", "full_name": "Alice Studymate"},
    )
    assert reg.status_code == 201
    token1 = reg.json()["access_token"]
    assert reg.json()["user"]["email"] == "alice@example.com"

    with Session() as db:
        u = db.query(User).filter(User.email == "alice@example.com").first()
        assert u is not None
        assert u.password_hash.startswith("$2b$")
        assert "StrongPassword123" not in u.password_hash

    # Duplicate email conflict
    dup_reg = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "password": "StrongPassword123", "full_name": "Alice Two"},
    )
    assert dup_reg.status_code == 409

    # Wrong password rejected
    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401

    # Valid /me then stateful logout revocation
    assert client.get("/api/v1/auth/me").status_code == 401
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token1}"})
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"

    lo = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token1}"})
    assert lo.status_code == 200
    revoked_me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token1}"})
    assert revoked_me.status_code == 401

    # Rate limit enforcement
    get_rate_limiter().reset()
    app.state.rate_limit_overrides = {"auth": 2}
    r1 = client.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "StrongPassword123"})
    r2 = client.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "StrongPassword123"})
    r3 = client.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "StrongPassword123"})
    assert r1.status_code == 200 and r2.status_code == 200
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers


def test_full_api_workflow_background_sse_hitl_rag_quiz_progress_and_isolation(api_client):
    client: TestClient = api_client["client"]

    # Register Alice and Bob
    r_a = client.post(
        "/api/v1/auth/register",
        json={"email": "alice_p7@example.com", "password": "Password123!", "full_name": "Alice P7"},
    )
    r_b = client.post(
        "/api/v1/auth/register",
        json={"email": "bob_p7@example.com", "password": "Password123!", "full_name": "Bob P7"},
    )
    tok_a = r_a.json()["access_token"]
    tok_b = r_b.json()["access_token"]
    hdr_a = {"Authorization": f"Bearer {tok_a}"}
    hdr_b = {"Authorization": f"Bearer {tok_b}"}

    # 1. Input validation on unsupported / forged upload
    bad_ext = client.post(
        "/api/v1/documents/upload",
        headers=hdr_a,
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400
    bad_pdf = client.post(
        "/api/v1/documents/upload",
        headers=hdr_a,
        files={"file": ("fake.pdf", b"not-a-pdf-header", "application/pdf")},
    )
    assert bad_pdf.status_code == 400

    # 2. Subject + dynamic syllabus upload
    exam_dt = (date.today() + timedelta(days=6)).isoformat()
    subj_resp = client.post(
        "/api/v1/subjects",
        headers=hdr_a,
        json={"name": "Operating Systems", "code": "OS", "exam_date": exam_dt},
    )
    assert subj_resp.status_code == 201
    subj_id = subj_resp.json()["id"]

    syl_resp = client.post(
        f"/api/v1/subjects/{subj_id}/syllabus",
        headers=hdr_a,
        json={
            "source_filename": "os_syl.txt",
            "raw_text": (
                "UNIT 1: Deadlocks and Synchronization\n"
                "Deadlock Characterization, Coffman Conditions, Banker's Algorithm\n"
                "UNIT 2: Virtual Memory\n"
                "Demand Paging and Thrashing\n"
            ),
        },
    )
    assert syl_resp.status_code == 201
    syl_id = syl_resp.json()["syllabus_id"]
    assert syl_resp.json()["material_coverage_pct"] == 0.0

    # 3. Background ingestion + SSE progress stream
    note_bytes = (
        b"Operating Systems Deadlock Lecture\n\n"
        b"A deadlock happens when processes block indefinitely waiting for resources held by each other. "
        b"The four Coffman conditions are Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait. "
        b"Banker's Algorithm checks resource safety before granting allocation requests.\n"
    )
    up1 = client.post(
        "/api/v1/documents/upload",
        headers=hdr_a,
        data={"subject_id": subj_id, "syllabus_id": syl_id, "daily_hours": "3.0", "background": "true"},
        files={"file": ("os_deadlocks.txt", note_bytes, "text/plain")},
    )
    assert up1.status_code == 202
    job1_id = up1.json()["job_id"]
    thread1_id = up1.json()["thread_id"]

    # Verify full JWT cannot be leaked in ?token= query param; short-lived /auth/sse-ticket or Bearer header works cleanly
    bad_sse = client.get(f"/api/v1/jobs/{job1_id}/events?token={tok_a}")
    assert bad_sse.status_code == 401
    tkt_resp = client.post("/api/v1/auth/sse-ticket", headers=hdr_a, json={"job_id": job1_id})
    assert tkt_resp.status_code == 200
    sse_ticket = tkt_resp.json()["ticket"]
    # SSE ticket must NOT work on regular REST endpoints
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {sse_ticket}"}).status_code == 401

    sse1 = client.get(f"/api/v1/jobs/{job1_id}/events?ticket={sse_ticket}")
    assert sse1.status_code == 200
    assert "text/event-stream" in sse1.headers["content-type"]
    last_ev1 = _parse_last_sse_payload(sse1.text)
    assert last_ev1["status"] == "completed"
    assert last_ev1["progress_pct"] == 100.0
    assert last_ev1["result"]["plan_updated"] is True

    # AgentRun logs & Subject coverage check
    runs = client.get(f"/api/v1/agents/runs?thread_id={thread1_id}", headers=hdr_a)
    assert runs.status_code == 200
    assert len(runs.json()) >= 3

    cov = client.get(f"/api/v1/subjects/{subj_id}/coverage", headers=hdr_a)
    assert cov.status_code == 200
    assert cov.json()["material_coverage_pct"] > 0.0

    # 4. Duplicate upload -> background job hits waiting_hitl -> SSE emits waiting_hitl -> resume via API
    up2 = client.post(
        "/api/v1/documents/upload",
        headers=hdr_a,
        data={"subject_id": subj_id, "syllabus_id": syl_id, "background": "true"},
        files={"file": ("os_deadlocks_dup.txt", note_bytes, "text/plain")},
    )
    assert up2.status_code == 202
    job2_id = up2.json()["job_id"]
    sse2 = client.get(f"/api/v1/jobs/{job2_id}/events", headers=hdr_a)
    last_ev2 = _parse_last_sse_payload(sse2.text)
    assert last_ev2["status"] == "waiting_hitl"
    dup_doc_id = last_ev2["result"]["document_id"]
    dup_thread_id = last_ev2["thread_id"]

    pend = client.get("/api/v1/documents/duplicates/pending", headers=hdr_a)
    assert pend.status_code == 200
    assert any(p["duplicate_doc_id"] == dup_doc_id for p in pend.json())

    res_hitl = client.post(
        f"/api/v1/documents/{dup_doc_id}/duplicate-decision",
        headers=hdr_a,
        json={"decision": "discard", "thread_id": dup_thread_id},
    )
    assert res_hitl.status_code == 200
    assert res_hitl.json()["duplicate_result"]["user_decision"] == "discard"
    doc_check = client.get(f"/api/v1/documents/{dup_doc_id}", headers=hdr_a)
    assert doc_check.json()["status"] == "discarded"
    job2_check = client.get(f"/api/v1/jobs/{job2_id}", headers=hdr_a)
    assert job2_check.json()["status"] == "completed"

    # 5. Grounded RAG Q&A (in-scope multi-item & single-fact citations + out-of-scope abstention + chat history)
    rag_ok = client.post(
        "/api/v1/rag/ask",
        headers=hdr_a,
        json={"question": "What are the four Coffman conditions for deadlock?", "subject_id": subj_id},
    )
    assert rag_ok.status_code == 200
    rag_body = rag_ok.json()
    assert rag_body["abstained"] is False
    assert "Mutual Exclusion" in rag_body["answer"]
    assert "Circular Wait" in rag_body["answer"]
    assert rag_body["ai_generated"] is True
    assert len(rag_body["citations"]) >= 1
    sess_id = rag_body["session_id"]

    rag_oos = client.post(
        "/api/v1/rag/ask",
        headers=hdr_a,
        json={"question": "What is the Keynesian multiplier in macroeconomics?", "session_id": sess_id},
    )
    assert rag_oos.status_code == 200
    assert rag_oos.json()["abstained"] is True
    assert rag_oos.json()["answer"] == ABSTAIN_MSG

    hist = client.get(f"/api/v1/rag/sessions/{sess_id}/messages", headers=hdr_a)
    assert hist.status_code == 200
    assert len(hist.json()) == 4

    # 6. Planner complete task preserves mastery_score=None while advancing study_completion_pct
    plan_res = client.get("/api/v1/plans/active", headers=hdr_a)
    assert plan_res.status_code == 200
    tasks = plan_res.json()["tasks"]
    assert len(tasks) >= 1
    first_task = tasks[0]
    done_res = client.patch(f"/api/v1/plans/tasks/{first_task['id']}/complete", headers=hdr_a)
    assert done_res.status_code == 200
    assert done_res.json()["study_completion_pct"] > 0.0

    # 7. Background quiz generation via SSE -> submit wrong answers -> ProgressTracking + parallel replan/easy quiz
    covered_topic_id = next(
        t["topic_id"] for t in cov.json()["topics"] if t["material_coverage_status"] in {"covered", "partial"}
    )
    q_bg = client.post(
        "/api/v1/quizzes/generate",
        headers=hdr_a,
        json={
            "topic_id": covered_topic_id,
            "subject_id": subj_id,
            "difficulty": "medium",
            "quiz_type": "mcq",
            "num_questions": 2,
            "background": True,
        },
    )
    assert q_bg.status_code == 200
    q_job_id = q_bg.json()["job_id"]
    sse_q = client.get(f"/api/v1/jobs/{q_job_id}/events", headers=hdr_a)
    q_done = _parse_last_sse_payload(sse_q.text)
    assert q_done["status"] == "completed"
    quiz_id = q_done["result"]["quiz_id"]

    q_detail = client.get(f"/api/v1/quizzes/{quiz_id}", headers=hdr_a)
    assert q_detail.status_code == 200
    wrong_ans = {q["question_id"]: "__wrong__" for q in q_detail.json()["questions"]}
    sub_res = client.post(
        f"/api/v1/quizzes/{quiz_id}/submit",
        headers=hdr_a,
        json={"answers": wrong_ans, "daily_hours": 3.0},
    )
    assert sub_res.status_code == 200
    sub_body = sub_res.json()
    assert sub_body["score_pct"] == 0.0
    assert sub_body["mastery_status"] == "weak"
    assert sub_body["requires_replan"] is True
    assert sub_body["plan_updated"] is True
    assert sub_body["next_quiz"]["difficulty"] == "easy"
    assert len(sub_body["question_results"]) == len(q_detail.json()["questions"])
    assert sub_body["question_results"][0]["correct_answer"]

    # Flashcard deck returns card back answer + citation cleanly, and models/performance serves manifest metrics
    fc = client.post(
        "/api/v1/quizzes/generate",
        headers=hdr_a,
        json={"topic_id": covered_topic_id, "subject_id": subj_id, "quiz_type": "flashcard", "num_questions": 1},
    )
    assert fc.status_code == 200
    assert fc.json()["questions"][0]["correct_answer"]

    perf = client.get("/api/v1/models/performance", headers=hdr_a)
    assert perf.status_code == 200
    assert "F_quiz_gen" in perf.json()["selected_models"]

    prog = client.get("/api/v1/progress/overview", headers=hdr_a)
    assert prog.status_code == 200
    assert prog.json()["assessed_topics_count"] == 1
    assert prog.json()["overall_study_completion_pct"] > 0.0

    # 8. Strict cross-user isolation (Bob cannot access Alice's resources or RAG chunks)
    assert client.get(f"/api/v1/subjects/{subj_id}/coverage", headers=hdr_b).status_code == 404
    assert client.get(f"/api/v1/documents/{dup_doc_id}", headers=hdr_b).status_code == 404
    assert client.get(f"/api/v1/rag/sessions/{sess_id}/messages", headers=hdr_b).status_code == 404
    assert client.patch(f"/api/v1/plans/tasks/{first_task['id']}/complete", headers=hdr_b).status_code == 404
    assert client.get(f"/api/v1/quizzes/{quiz_id}", headers=hdr_b).status_code == 404
    assert client.get(f"/api/v1/jobs/{job1_id}", headers=hdr_b).status_code == 404
    bob_rag = client.post(
        "/api/v1/rag/ask",
        headers=hdr_b,
        json={"question": "What are the four Coffman conditions for deadlock?"},
    )
    assert bob_rag.status_code == 200
    assert bob_rag.json()["abstained"] is True


def test_concurrent_flant5_adapter_switching_safety(api_client):
    Session = api_client["Session"]
    vstore: StudyMateVectorStore = api_client["vstore"]

    with Session() as db:
        from app.services.embedding_service import embed_texts
        from app.db.models import Document, DocumentChunk

        u = User(email="conc@example.com", password_hash="x", full_name="Conc User")
        db.add(u)
        db.flush()
        d = Document(
            user_id=u.id,
            original_filename="cn_tcp.txt",
            storage_path="cn_tcp.txt",
            mime_type="text/plain",
            doc_format="txt",
            sha256_hash="a" * 64,
            material_type="lecture_notes",
            classification_confidence=0.95,
            status="indexed",
        )
        db.add(d)
        db.flush()
        txt = (
            "TCP Fast Retransmit retransmits lost packets immediately upon receiving three duplicate ACKs. "
            "TCP Congestion Control uses Additive Increase Multiplicative Decrease (AIMD) to adjust the congestion window."
        )
        ch = DocumentChunk(
            document_id=d.id,
            user_id=u.id,
            chunk_index=0,
            page_number=1,
            section_title="TCP",
            text_content=txt,
            token_count=20,
            chroma_id="conc_chunk_1",
        )
        db.add(ch)
        db.commit()

        emb = embed_texts([txt])[0]
        vstore.upsert_chunks(
            ids=[ch.chroma_id],
            embeddings=[emb],
            documents=[txt],
            metadatas=[
                {
                    "user_id": u.id,
                    "doc_id": d.id,
                    "subject_id": "none",
                    "material_type": "lecture_notes",
                    "doc_format": "txt",
                    "source_filename": "cn_tcp.txt",
                    "ref_label": "p. 1",
                    "chunk_idx": 0,
                    "content_hash": "b" * 64,
                }
            ],
        )
        uid = u.id

    def _run_rag():
        return answer_grounded_question(vstore, user_id=uid, question="How many duplicate ACKs trigger TCP Fast Retransmit?")

    def _run_quiz():
        with Session() as tdb:
            return generate_topic_quiz(tdb, vstore, user_id=uid, difficulty="medium", quiz_type="mcq", num_questions=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_rag = pool.submit(_run_rag)
        f_quiz = pool.submit(_run_quiz)
        r_res = f_rag.result(timeout=60)
        q_res = f_quiz.result(timeout=60)

    assert not r_res.abstained
    assert q_res.question_count == 1
