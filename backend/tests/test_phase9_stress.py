"""Phase 9 stress, concurrency, large upload, RAG multi-item, memory, and SSE security tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import io
import json
import os
from pathlib import Path
import time

from fastapi.testclient import TestClient
import psutil
import pymupdf
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.rate_limit import get_rate_limiter
from app.db.chroma_client import StudyMateVectorStore
from app.db.models import Base
from app.db.session import get_db
from app.main import create_app


@pytest.fixture()
def stress_client(tmp_path: Path):
    db_path = tmp_path / "phase9_stress.db"
    ckpt_db = str(tmp_path / "phase9_ckpt.db")
    chroma_dir = tmp_path / "phase9_chroma"
    upload_dir = tmp_path / "phase9_uploads"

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
        yield {"client": client, "tmp_path": tmp_path}
    engine.dispose()


def _parse_last_sse(raw_text: str) -> dict:
    events: list[dict] = []
    for block in raw_text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    assert events, f"Empty SSE stream: {raw_text!r}"
    return events[-1]


def _make_multipage_pdf(pages: int) -> bytes:
    doc = pymupdf.open()
    for p in range(1, pages + 1):
        page = doc.new_page()
        text = (
            f"Operating Systems Textbook Chapter {p}\n"
            f"Page {p}: Process scheduling algorithms include FCFS, Shortest Job First, Priority Scheduling, "
            "and Round Robin time quantum preemption.\n"
            "Deadlocks occur only when the four Coffman conditions hold simultaneously: "
            "Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait.\n"
            f"Virtual memory page replacement policy LRU evicts the least recently used frame in unit {p}.\n"
        )
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 780), text)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def test_large_pdf_multipage_memory_sse_ticket_and_multi_item_rag(stress_client):
    client: TestClient = stress_client["client"]
    proc = psutil.Process(os.getpid())

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "stress1@example.com", "password": "Password123!", "full_name": "Stress One"},
    )
    assert reg.status_code == 201
    tok = reg.json()["access_token"]
    hdr = {"Authorization": f"Bearer {tok}"}

    subj = client.post(
        "/api/v1/subjects",
        headers=hdr,
        json={"name": "Operating Systems", "code": "OS", "exam_date": (date.today() + timedelta(days=5)).isoformat()},
    ).json()

    client.post(
        f"/api/v1/subjects/{subj['id']}/syllabus",
        headers=hdr,
        json={
            "source_filename": "os.txt",
            "raw_text": (
                "UNIT 1: Process Scheduling\nFCFS, SJF, Round Robin Scheduling\n"
                "UNIT 2: Deadlocks\nCoffman Conditions, Deadlock Prevention\n"
                "UNIT 3: Virtual Memory\nLRU Page Replacement\n"
            ),
        },
    )

    # Large 25-page PDF upload -> SSE Bearer header + multi-item RAG + RSS check
    pdf_bytes = _make_multipage_pdf(25)
    t0 = time.perf_counter()
    up = client.post(
        "/api/v1/documents/upload",
        headers=hdr,
        data={"subject_id": subj["id"], "background": "true"},
        files={"file": ("os_25pages.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 202
    job_id = up.json()["job_id"]

    # SSE works with Authorization: Bearer header (no URL token exposure)
    sse = client.get(f"/api/v1/jobs/{job_id}/events", headers=hdr)
    assert sse.status_code == 200
    ev = _parse_last_sse(sse.text)
    assert ev["status"] == "completed"
    doc_id = ev["result"]["document_id"]
    elapsed_ingest = time.perf_counter() - t0

    doc_meta = client.get(f"/api/v1/documents/{doc_id}", headers=hdr).json()
    assert doc_meta["chunk_count"] >= 10
    assert elapsed_ingest < 45.0

    # Multi-item RAG question returns all 4 Coffman conditions
    rag_multi = client.post(
        "/api/v1/rag/ask",
        headers=hdr,
        json={"question": "What are the four Coffman conditions?", "subject_id": subj["id"]},
    )
    assert rag_multi.status_code == 200
    ans = rag_multi.json()["answer"]
    assert rag_multi.json()["abstained"] is False
    for cond in ("Mutual Exclusion", "Hold and Wait", "No Preemption", "Circular Wait"):
        assert cond in ans

    # Out-of-scope still abstains reliably
    rag_oos = client.post(
        "/api/v1/rag/ask",
        headers=hdr,
        json={"question": "Explain CRISPR Cas9 bacterial immunity mechanisms.", "subject_id": subj["id"]},
    )
    assert rag_oos.json()["abstained"] is True

    # Reject full JWT in ?token= query string & verify ticket binding
    assert client.get(f"/api/v1/jobs/{job_id}/events?token={tok}").status_code == 401
    tkt = client.post("/api/v1/auth/sse-ticket", headers=hdr, json={"job_id": job_id}).json()["ticket"]
    assert client.get(f"/api/v1/jobs/{job_id}/events?ticket={tkt}").status_code == 200

    rss_mb = proc.memory_info().rss / (1024 * 1024)
    assert rss_mb < 2200.0


def test_concurrent_users_isolation_and_error_recovery(stress_client):
    client: TestClient = stress_client["client"]

    def _run_user_flow(idx: int) -> dict:
        email = f"conc_user_{idx}@example.com"
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": "Password123!", "full_name": f"Conc {idx}"},
        )
        assert reg.status_code == 201
        hdr = {"Authorization": f"Bearer {reg.json()['access_token']}"}
        subj_code = f"SUBJ{idx}"
        subj = client.post(
            "/api/v1/subjects",
            headers=hdr,
            json={"name": f"Topic Domain {idx}", "code": subj_code},
        ).json()

        unique_kw = f"QuantumAlgorithmToken{idx}" if idx == 1 else f"DatabaseLockingToken{idx}"
        note = (
            f"Lecture notes for user {idx}.\n"
            f"{unique_kw} is a deterministic verification mechanism used to validate concurrent tenant execution.\n"
            f"Phase Isolation{idx} ensures concurrent processes never leak intermediate transaction state.\n"
            f"Adapter Lock{idx} serializes multi-tenant model switching across shared weights.\n"
            f"State Recovery{idx} restores safe execution checkpoints after transient faults.\n"
        ).encode("utf-8")
        up = client.post(
            "/api/v1/documents/upload",
            headers=hdr,
            data={"subject_id": subj["id"], "background": "false"},
            files={"file": (f"note_{idx}.txt", note, "text/plain")},
        )
        assert up.status_code == 202
        assert up.json()["status"] == "completed"

        q = client.post(
            "/api/v1/quizzes/generate",
            headers=hdr,
            json={"subject_id": subj["id"], "difficulty": "medium", "quiz_type": "mcq", "num_questions": 1},
        )
        assert q.status_code == 200
        assert q.json()["question_count"] == 1
        return {"hdr": hdr, "doc_id": up.json()["document_id"], "quiz_id": q.json()["quiz_id"], "unique_kw": unique_kw}

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_user_flow, 1)
        f2 = pool.submit(_run_user_flow, 2)
        u1 = f1.result(timeout=90)
        u2 = f2.result(timeout=90)

    # Cross-user isolation checks after concurrent runs
    assert client.get(f"/api/v1/documents/{u2['doc_id']}", headers=u1["hdr"]).status_code == 404
    assert client.get(f"/api/v1/quizzes/{u1['quiz_id']}", headers=u2["hdr"]).status_code == 404
    cross_rag = client.post(
        "/api/v1/rag/ask",
        headers=u1["hdr"],
        json={"question": f"What mechanism uses {u2['unique_kw']}?"},
    )
    assert cross_rag.status_code == 200
    assert cross_rag.json()["abstained"] is True
