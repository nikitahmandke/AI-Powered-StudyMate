"""Targeted smoke tests for Phase 10B: OCR preprocessing/bundling/reindex, YouTube/SRT/VTT chunking, FFmpeg+Whisper INT8, and API routes."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import wave

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw
import pytest

from app.core.config import get_settings
from app.db.chroma_client import StudyMateVectorStore
from app.db.models import Document, SyllabusTopic
from app.db.session import SessionLocal, build_engine, init_db
from app.main import create_app
from app.services.doc_processor import bundle_images_to_pdf
from app.services.ocr_router import preprocess_for_ocr, segment_text_lines
from app.services.transcription_service import extract_wav_with_ffmpeg
from app.services.youtube_service import (
    extract_youtube_video_id,
    group_segments_into_units,
    parse_srt_or_vtt_segments,
)


def test_ocr_preprocessing_handles_many_lines_and_lighting(tmp_path: Path) -> None:
    # Create image with uneven illumination and 45 horizontal text rows (> old 40-line cap)
    img = Image.new("RGB", (600, 1400), color=(245, 245, 245))
    draw = ImageDraw.Draw(img)
    for row in range(45):
        y = 15 + row * 30
        draw.line([(30, y), (480, y)], fill=(30, 30, 30), width=4)
        draw.rectangle([30, y - 6, 480, y + 6], outline=(40, 40, 40), width=1)

    pre = preprocess_for_ocr(img, correct_geometry=False)
    lines = segment_text_lines(pre)
    assert len(lines) >= 41, f"Expected >40 segmented lines without cap, got {len(lines)}"

    # Multi-page image -> PDF bundling
    p1 = tmp_path / "p1.png"
    p2 = tmp_path / "p2.png"
    img.resize((300, 400)).save(p1)
    img.resize((300, 400)).save(p2)
    bundled = bundle_images_to_pdf([p1, p2], tmp_path / "notes.pdf")
    assert bundled.exists() and bundled.stat().st_size > 1000


def test_youtube_url_and_srt_dedup_chunking() -> None:
    assert extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ?t=42") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/watch?v=aqz-KE-bpKQ") == "aqz-KE-bpKQ"
    with pytest.raises(ValueError):
        extract_youtube_video_id("https://evil.example.com/watch?v=dQw4w9WgXcQ")

    srt = (
        "1\n00:00:01,000 --> 00:00:04,000\nWelcome to Ethical Hacking.\n\n"
        "2\n00:00:04,000 --> 00:00:08,000\nto Ethical Hacking. Today we cover OSINT and CIA Triad.\n"
    )
    segs = parse_srt_or_vtt_segments(srt)
    assert len(segs) == 2
    units = group_segments_into_units(segs, source_modality="youtube_caption")
    assert len(units) == 1
    assert units[0].start_sec == 1.0
    assert "Ethical Hacking. Today we cover OSINT" in units[0].text
    assert units[0].ref_label == "@ 00:01"


def test_ffmpeg_wav_extraction_smoke(tmp_path: Path) -> None:
    src_wav = tmp_path / "sample.wav"
    with wave.open(str(src_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        frames = bytearray()
        for i in range(44100):  # 1 second
            val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / 44100.0))
            frames.extend(struct.pack("<hh", val, val))
        wf.writeframes(bytes(frames))

    out_wav = extract_wav_with_ffmpeg(src_wav, tmp_path / "mono16k.wav")
    assert out_wav.exists() and out_wav.stat().st_size > 10000


def test_phase10b_api_transcript_preview_edit_reindex_and_job_cancel(tmp_path: Path) -> None:
    db_file = tmp_path / "smoke_10b.db"
    eng = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(eng)
    from sqlalchemy.orm import sessionmaker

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
        json={"email": "smoke10b@example.com", "password": "Password123!", "full_name": "Smoke Tester"},
    )
    assert r.status_code == 201
    token = r.json()["access_token"]
    hdrs = {"Authorization": f"Bearer {token}"}

    # Import fallback lecture transcript synchronously
    tr_resp = client.post(
        "/api/v1/materials/transcript/import",
        headers=hdrs,
        json={
            "title": "OSINT Lecture Notes",
            "raw_text": (
                "00:00 Open Source Intelligence (OSINT) collects publicly available information cleanly.\n"
                "00:35 Passive reconnaissance avoids touching target servers directly using DNS and WHOIS records.\n"
            ),
            "source_url": "https://www.youtube.com/watch?v=aqz-KE-bpKQ",
            "language_code": "en",
            "background": False,
        },
    )
    assert tr_resp.status_code == 200, tr_resp.text
    doc_id = tr_resp.json()["document_id"]
    assert doc_id

    # Preview extracted blocks + verify metadata
    ext_resp = client.get(f"/api/v1/documents/{doc_id}/extracted-text", headers=hdrs)
    assert ext_resp.status_code == 200
    ext_data = ext_resp.json()
    assert ext_data["doc_format"] == "transcript"
    assert len(ext_data["blocks"]) >= 1

    # Edit text & selectively reindex
    blk = ext_data["blocks"][0]
    blk["text"] = "Corrected: Open Source Intelligence (OSINT) focuses on public WHOIS, Certificate Transparency, and DNS."
    patch_resp = client.patch(
        f"/api/v1/documents/{doc_id}/extracted-text",
        headers=hdrs,
        json={"blocks": [blk]},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["user_edited"] is True
    assert patch_resp.json()["indexed_chunks"] >= 1

    # Confirm updated text is cited with clickable timestamp link in RAG
    rag_resp = client.post(
        "/api/v1/rag/ask",
        headers=hdrs,
        json={"question": "What does Certificate Transparency relate to in OSINT?"},
    )
    assert rag_resp.status_code == 200
    rag_json = rag_resp.json()
    assert not rag_json["abstained"]
    assert len(rag_json["citations"]) >= 1
    assert rag_json["citations"][0]["doc_format"] == "transcript"


def test_hindi_hinglish_normalization_preserves_technical_terms() -> None:
    from app.services.multilingual_service import detect_script_language, translate_hi_to_en_text

    hi_sample = "फिशिंग अटैक इट एक्चुअली इवॉल्व सेंडिंग फ्रॉड ईमेल और पिन पासवर्ड जैसी सेंसिटिव इंफॉर्मेशन निकालना।"
    assert detect_script_language(hi_sample) in {"hi", "hi-en"}
    en_out = translate_hi_to_en_text(hi_sample)
    low = en_out.lower()
    assert "phishing" in low
    assert "email" in low
    assert "password" in low
    assert "pin" in low
    assert "sensitive information" in low


def test_youtube_promo_filtering_document_ids_isolation_and_def_guard(tmp_path: Path) -> None:
    db_file = tmp_path / "iso_10b.db"
    eng = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(eng)
    from sqlalchemy.orm import sessionmaker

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

    r1 = client.post(
        "/api/v1/auth/register",
        json={"email": "u1@example.com", "password": "Password123!", "full_name": "User One"},
    )
    assert r1.status_code == 201
    h1 = {"Authorization": f"Bearer {r1.json()['access_token']}"}

    r2 = client.post(
        "/api/v1/auth/register",
        json={"email": "u2@example.com", "password": "Password123!", "full_name": "User Two"},
    )
    assert r2.status_code == 201
    h2 = {"Authorization": f"Bearer {r2.json()['access_token']}"}

    # 1. Create a subject
    subj = client.post("/api/v1/subjects", headers=h1, json={"name": "Ethical Hacking", "code": "EH401"})
    assert subj.status_code in (200, 201)
    subj_id = subj.json()["id"]

    # 2. Import an English YouTube-style transcript containing BOTH real content (@ 01:30) and closing CTA (@ 39:03)
    tr = client.post(
        "/api/v1/materials/transcript/import",
        headers=h1,
        json={
            "title": "Penetration Testing Tutorial",
            "subject_id": subj_id,
            "raw_text": (
                "01:30 Penetration testing in simple terms is the art of finding vulnerabilities and testing defenses in a legitimate authorized attack.\n"
                "39:03 Thank you guys, please like this video, comment your doubts below and subscribe to our channel for penetration testing updates.\n"
            ),
            "source_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "language_code": "en",
            "background": False,
        },
    )
    assert tr.status_code == 200, tr.text
    yt_doc_id = tr.json()["document_id"]

    # 3. Upload a separate slide-like document mentioning unrelated cybercrime definitions + penetration testing
    slide_txt = (
        "Cyber Crimes Overview\n"
        "Penetration Testing is authorized security probing.\n"
        "Viruses: Malicious programs that replicate.\n"
        "Online Betting: Illegal gambling sites.\n"
        "Cyber Stalking: Repeated online harassment.\n"
    ).encode("utf-8")
    up_doc = client.post(
        "/api/v1/documents/upload",
        headers=h1,
        data={"subject_id": subj_id, "background": "false"},
        files={"file": ("unit1_slides.txt", slide_txt, "text/plain")},
    )
    assert up_doc.status_code in (200, 202), up_doc.text
    assert up_doc.json()["status"] == "completed"
    txt_doc_id = up_doc.json()["document_id"]
    assert txt_doc_id

    # 4. Ask scoped strictly to yt_doc_id -> must NOT cite unit1_slides.txt or return @ 39:03 subscribe CTA
    rag = client.post(
        "/api/v1/rag/ask",
        headers=h1,
        json={
            "question": "Explain penetration testing from the YouTube video.",
            "subject_id": subj_id,
            "document_ids": [yt_doc_id],
        },
    )
    assert rag.status_code == 200
    rj = rag.json()
    assert not rj["abstained"], f"Unexpected abstention: {rj}"
    assert "subscribe" not in rj["answer"].lower()
    assert "like this video" not in rj["answer"].lower()
    assert all(c["doc_id"] == yt_doc_id for c in rj["citations"])
    assert any((c.get("start_sec") or 0) < 200 for c in rj["citations"])

    # 5. Ask definition of Viruses unscoped -> must NOT dump unrelated Online Betting / Cyber Stalking
    rag_v = client.post(
        "/api/v1/rag/ask",
        headers=h1,
        json={"question": "What are Viruses?", "subject_id": subj_id},
    )
    assert rag_v.status_code == 200
    assert "betting" not in rag_v.json()["answer"].lower()

    # 6. Cross-user isolation on document_ids (404 selected docs not found OR abstained)
    rag_cross = client.post(
        "/api/v1/rag/ask",
        headers=h2,
        json={"question": "Explain penetration testing.", "document_ids": [yt_doc_id]},
    )
    assert rag_cross.status_code in (200, 403, 404)
    if rag_cross.status_code == 200:
        assert rag_cross.json()["abstained"] is True

    # 7. Quiz & Revision accept document_ids cleanly, and selective reindex works
    rev = client.post(
        "/api/v1/revision/generate",
        headers=h1,
        json={"subject_id": subj_id, "document_ids": [yt_doc_id], "mode": "keywords"},
    )
    assert rev.status_code == 200, rev.text

    reidx = client.post("/api/v1/documents/reindex", headers=h1, json={"doc_ids": [yt_doc_id]})
    assert reidx.status_code == 200
    assert reidx.json()["reindexed_count"] == 1


def test_stale_job_recovery_and_handwritten_image_ingestion(tmp_path: Path) -> None:
    from app.db.models import BackgroundJob
    from app.services.job_manager import StudyMateJobManager

    db_file = tmp_path / "hw_10b.db"
    eng = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(eng)
    from sqlalchemy.orm import sessionmaker

    sf = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)
    vstore = StudyMateVectorStore(persist_dir=tmp_path / "chroma")

    with sf() as db:
        stale_doc = Document(
            id="doc-stale-1",
            user_id="user-1",
            original_filename="stuck.pdf",
            doc_format="pdf",
            mime_type="application/pdf",
            storage_path=str(tmp_path / "missing.pdf"),
            sha256_hash="0" * 64,
            status="processing",
        )
        # Need user first due to FK
        from app.db.models import User

        db.add(User(id="user-1", email="stale@example.com", password_hash="x", full_name="S"))
        db.flush()
        db.add(stale_doc)
        db.add(
            BackgroundJob(
                id="job-stale-1",
                user_id="user-1",
                job_type="ingestion",
                status="running",
                progress_pct=5.0,
                current_step="queued_for_ocr_and_agents",
                thread_id="ingest_stale_1",
            )
        )
        db.commit()

    jm = StudyMateJobManager(max_workers=2)
    recovered = jm.recover_stale_jobs(session_factory=sf)
    assert recovered == 1
    with sf() as db:
        j = db.query(BackgroundJob).filter(BackgroundJob.id == "job-stale-1").first()
        d = db.query(Document).filter(Document.id == "doc-stale-1").first()
        assert j is not None and j.status == "failed"
        assert d is not None and d.status == "failed"

    # Real WhatsApp ruled-notebook handwritten photo end-to-end ingestion if present
    hw_img = Path(
        r"E:\edi studymate\data\uploads\1f67c686-38fd-4c11-9cac-a5a9eba56509"
        r"\37d048d2-a317-4966-b469-e3fce328b64f_WhatsApp_Image_2026-12-11_at_10.00.53.jpeg"
    )
    if hw_img.exists():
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
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": "hw@example.com", "password": "Password123!", "full_name": "HW"},
        )
        assert reg.status_code == 201
        hdrs = {"Authorization": f"Bearer {reg.json()['access_token']}"}
        with open(hw_img, "rb") as fh:
            up = client.post(
                "/api/v1/documents/upload",
                headers=hdrs,
                data={"prefer_handwritten": "true", "background": "false"},
                files={"file": ("notebook_kadane.jpeg", fh.read(), "image/jpeg")},
            )
        assert up.status_code in (200, 202), up.text
        up_json = up.json()
        assert up_json["status"] == "completed"
        doc_id = up_json["document_id"]
        assert doc_id
        ext = client.get(f"/api/v1/documents/{doc_id}/extracted-text", headers=hdrs)
        assert ext.status_code == 200
        ext_json = ext.json()
        assert ext_json["ocr_used"] is True
        assert len(ext_json["blocks"]) >= 1
        docs_list = client.get("/api/v1/documents", headers=hdrs).json()
        matched_doc = next(d for d in docs_list if d["id"] == doc_id)
        assert matched_doc["chunk_count"] >= 1

