"""Targeted smoke tests for Phase 10C: Unit/Subject Smart Revision, Subject/Material management, and Optimized OCR."""

from __future__ import annotations

from pathlib import Path
import time

import fitz
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.db.chroma_client import StudyMateVectorStore
from app.db.models import (
    Document,
    DocumentChunk,
    Quiz,
    QuizAttempt,
    RevisionArtifact,
    SyllabusTopic,
    TopicMastery,
)
from app.db.session import build_engine, init_db
from app.main import create_app
from app.services.doc_processor import extract_document


def _make_test_client(tmp_path: Path, email: str):
    db_file = tmp_path / "smoke_10c.db"
    eng = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(eng)
    sf = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)
    vstore = StudyMateVectorStore(persist_dir=tmp_path / "chroma")

    app = create_app()
    app.state.session_factory = sf
    app.state.vector_store = vstore
    app.state.upload_dir = tmp_path / "uploads"
    app.state.checkpoint_db_path = str(tmp_path / "lg_ckpt.db")

    from app.db.session import get_db

    def _override_db():
        d = sf()
        try:
            yield d
        finally:
            d.close()

    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)

    r = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "Password123!", "full_name": "Phase10C Tester"},
    )
    assert r.status_code == 201, r.text
    token = r.json()["access_token"]
    hdrs = {"Authorization": f"Bearer {token}"}
    return client, hdrs, sf, vstore, r.json()["user"]["id"]


def test_phase10c_unit_and_subject_smart_revision_and_cache_invalidation(tmp_path: Path) -> None:
    client, hdrs, sf, _, _ = _make_test_client(tmp_path, "rev10c@example.com")

    s_resp = client.post(
        "/api/v1/subjects",
        headers=hdrs,
        json={"code": "EH101", "name": "Ethical Hacking"},
    )
    assert s_resp.status_code == 201, s_resp.text
    subj_id = s_resp.json()["id"]

    syl_resp = client.post(
        f"/api/v1/subjects/{subj_id}/syllabus",
        headers=hdrs,
        json={
            "source_filename": "eh_syl.txt",
            "raw_text": (
                "Unit 1: Security Fundamentals\n"
                "- CIA Triad\n"
                "- Threat Modeling\n"
                "Unit 2: Reconnaissance\n"
                "- Open Source Intelligence\n"
                "- Active Port Scanning\n"
            ),
        },
    )
    assert syl_resp.status_code == 201, syl_resp.text

    content = (
        "Unit 1 Security Fundamentals.\n"
        "CIA Triad stands for Confidentiality, Integrity, and Availability. "
        "Confidentiality ensures data is accessible only to authorized users. "
        "Integrity guarantees accuracy and prevents tampering. "
        "Availability ensures systems remain operational for authorized access.\n\n"
        "Unit 2 Reconnaissance.\n"
        "Open Source Intelligence (OSINT) gathers publicly accessible information from DNS, WHOIS, "
        "and Certificate Transparency logs without directly touching target infrastructure.\n"
    ).encode("utf-8")

    up_resp = client.post(
        "/api/v1/documents/upload",
        headers=hdrs,
        data={"subject_id": subj_id, "background": "false", "daily_hours": "2.0"},
        files={"file": ("eh_notes.txt", content, "text/plain")},
    )
    assert up_resp.status_code in (200, 202), up_resp.text
    doc_id = up_resp.json()["document_id"]
    assert doc_id

    # Unit-scope revision
    unit_rev = client.post(
        "/api/v1/revision/generate",
        headers=hdrs,
        json={"subject_id": subj_id, "unit_number": 1, "scope": "unit", "mode": "summary"},
    )
    assert unit_rev.status_code == 200, unit_rev.text
    u_data = unit_rev.json()
    assert isinstance(u_data["content"], dict)
    assert u_data["content"].get("scope") == "unit"
    assert len(u_data["content"].get("units", [])) >= 1
    assert isinstance(u_data["content"].get("revision_questions", []), list)
    missing_titles = [m["topic_title"] if isinstance(m, dict) else str(m) for m in u_data["content"].get("missing_topics", [])]
    assert any("Threat" in t for t in missing_titles), f"Expected missing topic Threat Modeling, got {missing_titles}"

    # Subject-scope async revision + artifact fetch
    async_rev = client.post(
        "/api/v1/revision/generate/async",
        headers=hdrs,
        json={"subject_id": subj_id, "scope": "subject", "mode": "summary"},
    )
    assert async_rev.status_code in (200, 202), async_rev.text
    job_id = async_rev.json()["id"]

    art_id = None
    for _ in range(60):
        jr = client.get(f"/api/v1/jobs/{job_id}", headers=hdrs).json()
        if jr["status"] == "completed":
            art_id = jr["result"]["artifact_id"]
            break
        assert jr["status"] != "failed", jr
        time.sleep(0.1)
    assert art_id

    art_resp = client.get(f"/api/v1/revision/artifacts/{art_id}", headers=hdrs)
    assert art_resp.status_code == 200
    s_data = art_resp.json()
    assert s_data["content"].get("scope") == "subject"
    assert len(s_data["content"].get("units", [])) == 2

    # Cache invalidation on reprocess
    with sf() as db:
        assert db.query(RevisionArtifact).count() >= 2
    reproc = client.post(f"/api/v1/documents/{doc_id}/reprocess", headers=hdrs)
    assert reproc.status_code == 200, reproc.text
    with sf() as db:
        assert db.query(RevisionArtifact).count() == 0, "Expected revision cache invalidation after document reprocess"


def test_phase10c_subject_edit_archive_syllabus_preview_and_delete(tmp_path: Path) -> None:
    client, hdrs, sf, _, user_id = _make_test_client(tmp_path, "subj10c@example.com")

    s_resp = client.post(
        "/api/v1/subjects",
        headers=hdrs,
        json={"code": "CN101", "name": "Computer Networks"},
    )
    assert s_resp.status_code == 201
    subj_id = s_resp.json()["id"]

    syl_resp = client.post(
        f"/api/v1/subjects/{subj_id}/syllabus",
        headers=hdrs,
        json={
            "source_filename": "cn.txt",
            "raw_text": "Unit 1: Transport Layer\n- TCP Congestion Control\n- UDP Protocol\n",
        },
    )
    assert syl_resp.status_code == 201

    # Seed mastery on TCP Congestion Control to verify preservation on syllabus replace
    with sf() as db:
        tcp_topic = db.query(SyllabusTopic).filter(SyllabusTopic.topic_title.contains("TCP")).first()
        assert tcp_topic is not None
        tcp_id = tcp_topic.id
        mastery = db.query(TopicMastery).filter_by(user_id=user_id, topic_id=tcp_id).first()
        if mastery is None:
            mastery = TopicMastery(user_id=user_id, topic_id=tcp_id)
            db.add(mastery)
        mastery.mastery_status = "developing"
        mastery.mastery_score = 0.77
        mastery.attempts_count = 3
        db.commit()

    up = client.post(
        "/api/v1/documents/upload",
        headers=hdrs,
        data={"subject_id": subj_id, "background": "false"},
        files={"file": ("cn_notes.txt", b"TCP Congestion Control uses AIMD and slow start windows.", "text/plain")},
    )
    assert up.status_code in (200, 202), up.text
    doc_id = up.json()["document_id"]

    # Edit & archive
    patch_s = client.patch(
        f"/api/v1/subjects/{subj_id}",
        headers=hdrs,
        json={
            "name": "Advanced Computer Networks",
            "code": "CN201",
            "daily_hours_pref": 3.5,
            "notes": "Focus on transport protocols",
            "is_archived": True,
        },
    )
    assert patch_s.status_code == 200, patch_s.text
    assert patch_s.json()["code"] == "CN201"
    assert patch_s.json()["is_archived"] is True

    active_only = client.get("/api/v1/subjects", headers=hdrs).json()
    assert all(x["id"] != subj_id for x in active_only)
    with_arch = client.get("/api/v1/subjects?include_archived=true", headers=hdrs).json()
    assert any(x["id"] == subj_id for x in with_arch)

    client.patch(f"/api/v1/subjects/{subj_id}", headers=hdrs, json={"is_archived": False})

    # Syllabus parse preview + stable replacement
    new_syl_text = "Unit 1: Transport Layer\n- TCP Congestion Control\n- QUIC Multiplexing\n"
    prev_resp = client.post(
        f"/api/v1/subjects/{subj_id}/syllabus/preview",
        headers=hdrs,
        json={"source_filename": "cn_v2.txt", "raw_text": new_syl_text},
    )
    assert prev_resp.status_code == 200, prev_resp.text
    assert prev_resp.json()["preserved_topics_count"] >= 1

    apply_resp = client.post(
        f"/api/v1/subjects/{subj_id}/syllabus",
        headers=hdrs,
        json={"source_filename": "cn_v2.txt", "raw_text": new_syl_text},
    )
    assert apply_resp.status_code == 201
    with sf() as db:
        preserved_tcp = db.get(SyllabusTopic, tcp_id)
        assert preserved_tcp is not None
        mastery = db.query(TopicMastery).filter_by(user_id=user_id, topic_id=tcp_id).first()
        assert mastery is not None and abs(mastery.mastery_score - 0.77) < 1e-6

    # Delete impact + delete retaining materials as unassigned
    imp = client.get(f"/api/v1/subjects/{subj_id}/impact", headers=hdrs)
    assert imp.status_code == 200
    assert imp.json()["documents_count"] == 1

    del_retain = client.delete(f"/api/v1/subjects/{subj_id}?delete_materials=false", headers=hdrs)
    assert del_retain.status_code == 200, del_retain.text
    assert del_retain.json()["deleted_documents"] == 0
    assert del_retain.json()["reassigned_unassigned_documents"] == 1
    with sf() as db:
        kept_doc = db.get(Document, doc_id)
        assert kept_doc is not None and kept_doc.subject_id is None

    # Create second subject & delete cascade with materials
    s2_id = client.post("/api/v1/subjects", headers=hdrs, json={"code": "TMP1", "name": "Temp"}).json()["id"]
    doc2_id = (
        client.post(
            "/api/v1/documents/upload",
            headers=hdrs,
            data={"subject_id": s2_id, "background": "false"},
            files={"file": ("temp_del.txt", b"UniqueDeleteCascadeToken42 in Temp subject.", "text/plain")},
        )
        .json()["document_id"]
    )
    del_all = client.delete(f"/api/v1/subjects/{s2_id}?delete_materials=true", headers=hdrs)
    assert del_all.status_code == 200
    assert del_all.json()["deleted_documents"] == 1
    with sf() as db:
        assert db.get(Document, doc2_id) is None


def test_phase10c_material_rename_reassign_delete_and_non_retrievability(tmp_path: Path) -> None:
    client, hdrs, sf, _, user_id = _make_test_client(tmp_path, "mat10c@example.com")

    s1_id = client.post("/api/v1/subjects", headers=hdrs, json={"code": "SUB1", "name": "Security"}).json()["id"]
    s2_id = client.post("/api/v1/subjects", headers=hdrs, json={"code": "SUB2", "name": "Distributed Systems"}).json()["id"]

    client.post(
        f"/api/v1/subjects/{s1_id}/syllabus",
        headers=hdrs,
        json={"source_filename": "s1.txt", "raw_text": "Unit 1: Protocols\n- Zephyr Quantum Protocol\n"},
    )

    doc_resp = client.post(
        "/api/v1/documents/upload",
        headers=hdrs,
        data={"subject_id": s1_id, "background": "false"},
        files={
            "file": (
                "zephyr_notes.txt",
                b"ZephyrQuantumProtocol99 uses ephemeral lattice handshakes to prevent replay attacks cleanly.",
                "text/plain",
            )
        },
    )
    assert doc_resp.status_code in (200, 202), doc_resp.text
    doc_id = doc_resp.json()["document_id"]

    with sf() as db:
        stored_path = Path(db.get(Document, doc_id).storage_path)
        assert stored_path.exists()
        # Historical quiz attempt must survive material deletion
        q = Quiz(id="quiz-hist-1", user_id=user_id, difficulty="medium", quiz_type="mcq")
        db.add(q)
        db.flush()
        db.add(
            QuizAttempt(
                user_id=user_id,
                quiz_id="quiz-hist-1",
                score_pct=85.0,
                answers_json="{}",
            )
        )
        db.commit()

    # Rename + Reassign to S2
    patch_d = client.patch(
        f"/api/v1/documents/{doc_id}",
        headers=hdrs,
        json={"original_filename": "renamed_zephyr.txt", "subject_id": s2_id, "update_subject": True},
    )
    assert patch_d.status_code == 200, patch_d.text
    assert patch_d.json()["original_filename"] == "renamed_zephyr.txt"
    assert patch_d.json()["subject_id"] == s2_id

    # Verify vector isolation after reassignment: S1 abstains, S2 retrieves
    rag_s1 = client.post(
        "/api/v1/rag/ask",
        headers=hdrs,
        json={"question": "What does ZephyrQuantumProtocol99 use?", "subject_id": s1_id},
    )
    assert rag_s1.status_code == 200
    assert rag_s1.json()["abstained"] is True

    rag_s2 = client.post(
        "/api/v1/rag/ask",
        headers=hdrs,
        json={"question": "What does ZephyrQuantumProtocol99 use?", "subject_id": s2_id},
    )
    assert rag_s2.status_code == 200
    assert rag_s2.json()["abstained"] is False
    assert any((c.get("doc_id") or c.get("document_id")) == doc_id for c in rag_s2.json()["citations"])

    # Delete material & verify zero retrievability + file/chunk cleanup + preserved QuizAttempt
    del_d = client.delete(f"/api/v1/documents/{doc_id}", headers=hdrs)
    assert del_d.status_code == 200, del_d.text
    assert del_d.json()["deleted_document_id"] == doc_id
    assert del_d.json()["deleted_chunks"] >= 1
    assert del_d.json()["removed_disk_file"] is True

    with sf() as db:
        assert db.get(Document, doc_id) is None
        assert db.query(DocumentChunk).filter_by(document_id=doc_id).count() == 0
        assert db.query(QuizAttempt).filter_by(user_id=user_id, quiz_id="quiz-hist-1").count() == 1
    assert not stored_path.exists()

    rag_after = client.post(
        "/api/v1/rag/ask",
        headers=hdrs,
        json={"question": "What does ZephyrQuantumProtocol99 use?", "subject_id": s2_id},
    )
    assert rag_after.status_code == 200
    assert rag_after.json()["abstained"] is True


def test_phase10c_ocr_modes_page_range_and_cache_resume(tmp_path: Path, monkeypatch) -> None:
    cache_dir = tmp_path / "ml_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ML_CACHE_ROOT", str(cache_dir))
    get_settings.cache_clear()

    try:
        pdf_path = tmp_path / "handwritten_3p.pdf"
        doc = fitz.open()
        for idx, label in enumerate(["Page One Alpha Notes", "Page Two Turing Tape", "Page Three Halting"], start=1):
            img = Image.new("RGB", (650, 220), color=(250, 248, 242))
            draw = ImageDraw.Draw(img)
            draw.text((35, 65), f"{label} Section {idx}", fill=(15, 20, 35))
            img_file = tmp_path / f"hw_{idx}.png"
            img.save(img_file)
            page = doc.new_page(width=650, height=220)
            page.insert_image(page.rect, filename=str(img_file))
        doc.save(pdf_path)
        doc.close()

        events: list[tuple[float, str, dict | None]] = []

        def _cb(pct: float, step: str, telemetry: dict | None = None) -> None:
            events.append((pct, step, telemetry))

        # Cold Fast Mode with page range 1..2
        res1 = extract_document(
            pdf_path,
            "pdf",
            prefer_handwritten=True,
            ocr_mode="fast",
            page_start=1,
            page_end=2,
            progress_cb=_cb,
        )
        assert res1.page_or_slide_count == 3
        assert len(res1.units) == 2
        assert {u.page_number for u in res1.units} == {1, 2}
        assert any(t and t.get("total_pages") == 2 and t.get("ocr_mode") == "fast" for _, _, t in events)

        ocr_cache_root = cache_dir / "ocr_cache"
        cached_files = list(ocr_cache_root.rglob("page_*.json"))
        assert len(cached_files) == 2

        # Warm cache resume
        events2: list[tuple[float, str, dict | None]] = []
        res2 = extract_document(
            pdf_path,
            "pdf",
            prefer_handwritten=True,
            ocr_mode="fast",
            page_start=1,
            page_end=2,
            progress_cb=lambda p, s, t=None: events2.append((p, s, t)),
        )
        assert len(res2.units) == 2
        assert any(t and t.get("cached_hit") is True for _, _, t in events2)

        # Accurate mode smoke check on page 2 only
        res_acc = extract_document(
            pdf_path,
            "pdf",
            prefer_handwritten=True,
            ocr_mode="accurate",
            page_start=2,
            page_end=2,
        )
        assert len(res_acc.units) == 1
        assert all(u.page_number == 2 for u in res_acc.units)
    finally:
        get_settings.cache_clear()
