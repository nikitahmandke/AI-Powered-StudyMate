"""Comprehensive Phase 10A Regression Suite covering Batches 1-8 fixes & Unseen Subject Generalization."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
from pptx import Presentation
import pytest

from sqlalchemy.orm import sessionmaker

from app.core.security import hash_password
from app.db.chroma_client import StudyMateVectorStore
from app.db.models import QuizQuestion, StudyTask, Subject, Syllabus, SyllabusTopic, TopicMastery, User
from app.db.session import build_engine, init_db
from app.services.classifier_service import classify_material_text
from app.services.doc_processor import extract_document
from app.services.planner_service import generate_personalized_plan
from app.services.progress_service import grade_question_response, mark_study_task_completed
from app.services.quiz_service import generate_topic_quiz
from app.services.rag_service import answer_grounded_question
from app.services.revision_service import generate_or_get_revision, record_flashcard_review
from app.services.syllabus_service import create_syllabus_for_subject, map_syllabus_coverage
from app.services.text_chunker import chunk_extracted_units


@pytest.fixture()
def isolated_env(tmp_path: Path):
    db_file = tmp_path / "phase10a_test.db"
    chroma_dir = tmp_path / "chroma"
    engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    SessionMaker = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    init_db(engine)
    db = SessionMaker()
    vstore = StudyMateVectorStore(chroma_dir)

    user = User(email="os_student@example.com", password_hash=hash_password("Pass123!"), full_name="DBMS Test Student")
    db.add(user)
    db.commit()
    db.refresh(user)
    yield db, vstore, user, tmp_path
    db.close()


def test_pptx_sidebar_boilerplate_table_and_classifier_fix(isolated_env):
    """Batch 1 Regression: strip repeated sidebar TOC, extract tables, avoid 'example'->question_bank false positive."""
    db, _, _, tmp_path = isolated_env
    prs = Presentation()
    layout = prs.slide_layouts[6]
    sidebar_toc = "1.1 Overview\n1.2 Normalization\n1.3 Indexing\n1.4 Transactions\n1.5 Recovery\n1.6 Concurrency"

    # Slide 1-4 carry identical navigation sidebar TOC + unique table / body
    s1 = prs.slides.add_slide(layout)
    s1.shapes.add_textbox(0, 0, 2000000, 4000000).text = sidebar_toc
    s1.shapes.add_textbox(2500000, 0, 5000000, 4000000).text = (
        "ACID Properties\nAtomicity ensures transactions complete fully or roll back.\nExample: Bank transfer debit and credit."
    )
    tbl = s1.shapes.add_table(2, 2, 2500000, 3000000, 4000000, 1000000).table
    tbl.cell(0, 0).text = "Property"
    tbl.cell(0, 1).text = "Guarantee"
    tbl.cell(1, 0).text = "Isolation"
    tbl.cell(1, 1).text = "Concurrent transactions do not interfere"

    for i, body_txt in enumerate([
        "Boyce-Codd Normal Form (BCNF)\nA relation is in BCNF if every determinant is a candidate key.",
        "B+ Tree Indexing\nA balanced tree index keeps all data pointers in leaf blocks.",
        "Two-Phase Locking (2PL)\nTransactions acquire locks in growing phase and release in shrinking phase.",
    ], start=2):
        sx = prs.slides.add_slide(layout)
        sx.shapes.add_textbox(0, 0, 2000000, 4000000).text = sidebar_toc
        sx.shapes.add_textbox(2500000, 0, 5000000, 4000000).text = body_txt

    pptx_path = tmp_path / "dbms_unit1_notes.pptx"
    prs.save(str(pptx_path))

    ext_res = extract_document(pptx_path, doc_format="pptx")
    chunks = chunk_extracted_units(ext_res.units)
    joined = "\n".join(c.text for c in chunks)

    # Sidebar TOC must not repeat identically inside content chunks
    assert "ACID Properties" in joined
    assert "Guarantee: Concurrent transactions do not interfere" in joined
    assert joined.count("1.1 Overview") <= 1

    # Classifier must NOT tag notes containing "Example:" as question_bank
    cls = classify_material_text(
        "Database Management ACID Properties BCNF Example: Bank transfer debit and credit",
        doc_format="pptx",
        filename="dbms_unit1_notes.pptx",
    )
    assert cls.material_type != "question_bank"


def test_unseen_subject_hierarchical_syllabus_rag_planner_quiz_revision_and_isolation(isolated_env):
    """Batches 2-7 Generalization: Second unseen subject (DBMS) end-to-end without hardcoding."""
    db, vstore, user, tmp_path = isolated_env
    subj = Subject(
        user_id=user.id,
        name="Database Management Systems",
        code="DBMS",
        exam_date=date.today() + timedelta(days=6),
    )
    db.add(subj)
    db.commit()
    db.refresh(subj)

    raw_syl = (
        "UNIT I: Relational Model & Normalization\n"
        "Relational Algebra and Keys\n"
        "Normalization: First Normal Form (1NF), Second Normal Form (2NF), BCNF\n"
        "UNIT II: Transactions & Concurrency\n"
        "ACID Properties: Atomicity, Consistency, Isolation, Durability\n"
        "Two-Phase Locking (2PL) Protocol\n"
        "UNIT III: Storage & Indexing\n"
        "B+ Tree Indexing\n"
        "Hashing Techniques\n"
        "UNIT IV: Distributed Databases\n"
        "Two-Phase Commit Protocol\n"
        "CAP Theorem and Sharding\n"
    )
    syl = create_syllabus_for_subject(db, user.id, subj.id, "dbms_syllabus.txt", raw_text=raw_syl)
    parsed_topics = db.query(SyllabusTopic).filter(SyllabusTopic.syllabus_id == syl.id).all()
    unit_nums = sorted({t.unit_number for t in parsed_topics})
    assert unit_nums == [1, 2, 3, 4]
    main_topics = [t for t in parsed_topics if t.node_level == "topic"]
    assert 4 <= len(main_topics) <= 10

    # Index Unit I & II notes into SQLite + ChromaDB
    from app.db.models import Document, DocumentChunk

    doc = Document(
        user_id=user.id,
        subject_id=subj.id,
        original_filename="DBMS_Unit1_2.txt",
        storage_path=str(tmp_path / "dbms.txt"),
        mime_type="text/plain",
        sha256_hash="hash_dbms_1",
        doc_format="txt",
        material_type="lecture_notes",
        classification_confidence=0.9,
        status="indexed",
    )
    db.add(doc)
    db.flush()

    from app.services.embedding_service import embed_texts

    c1_txt = (
        "ACID Properties define transaction guarantees: Atomicity ensures all-or-nothing execution; "
        "Consistency preserves database invariants; Isolation prevents concurrent interference; Durability persists committed state."
    )
    c2_txt = (
        "Boyce-Codd Normal Form (BCNF) requires every determinant in a functional dependency to be a candidate key. "
        "The Two-Phase Locking (2PL) protocol enforces a Growing Phase followed by a Shrinking Phase to guarantee conflict serializability."
    )
    embs = embed_texts([c1_txt, c2_txt])
    for idx, (txt, emb) in enumerate([(c1_txt, embs[0]), (c2_txt, embs[1])]):
        cid = f"dbms_c_{idx}"
        db.add(
            DocumentChunk(
                id=cid,
                document_id=doc.id,
                user_id=user.id,
                chunk_index=idx,
                page_number=idx + 1,
                text_content=txt,
                chroma_id=cid,
            )
        )
        vstore.upsert_chunks(
            ids=[cid],
            embeddings=[emb],
            documents=[txt],
            metadatas=[
                {
                    "user_id": user.id,
                    "doc_id": doc.id,
                    "subject_id": subj.id,
                    "material_type": "lecture_notes",
                    "doc_format": "txt",
                    "source_filename": doc.original_filename,
                    "ref_label": f"p. {idx+1}",
                    "chunk_idx": idx,
                    "content_hash": f"chash_{idx}",
                }
            ],
        )
    db.commit()

    report = map_syllabus_coverage(db, vstore, user.id, syl.id, scope_to_subject=True)
    by_title = {t["topic_title"]: t for t in report.topics}
    assert by_title["Two-Phase Locking (2PL) Protocol"]["coverage_status"] in {"covered", "partial"}
    assert by_title["CAP Theorem and Sharding"]["coverage_status"] == "missing"

    # Batch 3 RAG: Answer grounded Unit II question & Abstain on missing Unit IV CAP Theorem
    ans_acid = answer_grounded_question(vector_store=vstore, user_id=user.id, question="What are the ACID properties?", subject_id=subj.id)
    assert not ans_acid.abstained
    assert "Atomicity" in ans_acid.answer and "Durability" in ans_acid.answer
    assert ans_acid.citations and ans_acid.citations[0].source_filename == "DBMS_Unit1_2.txt"

    ans_cap = answer_grounded_question(vector_store=vstore, user_id=user.id, question="Explain CAP Theorem and sharding?", subject_id=subj.id)
    assert ans_cap.abstained

    # Batch 4 Study Planner: Daily cap respected & missing topics flagged
    plan = generate_personalized_plan(db, user.id, daily_hours=1.5, horizon_days=7, subject_id=subj.id)
    plan_tasks = db.query(StudyTask).filter(StudyTask.plan_id == plan.plan_id).all()
    by_day: dict[str, int] = {}
    for t in plan_tasks:
        by_day[str(t.scheduled_date)] = by_day.get(str(t.scheduled_date), 0) + t.duration_mins
    assert by_day and max(by_day.values()) <= 90
    assert plan.missing_material_topics_count >= 2

    # Batch 5 Quiz & Semantic Grading + Batch 7 Mastery Independence
    acid_topic_id = next((t.id for t in main_topics if "acid" in t.topic_title.lower()), main_topics[0].id)
    cap_topic_id = next((t.id for t in main_topics if "cap" in t.topic_title.lower()), main_topics[-1].id)

    q_missing = generate_topic_quiz(db, vstore, user.id, topic_id=cap_topic_id, subject_id=subj.id, quiz_type="mcq", num_questions=2)
    assert q_missing.question_count == 0

    fake_q = QuizQuestion(
        quiz_id="dummy",
        question_text="Explain Two-Phase Locking.",
        options_json=None,
        correct_answer="Two-Phase Locking enforces a growing phase and shrinking phase for serializability.",
        explanation="2PL ensures serializability.",
        source_citation="DBMS_Unit1_2.txt, p. 2",
        grounding_verified=True,
    )
    g_para = grade_question_response(fake_q, "2PL uses growing and shrinking phases to guarantee conflict serializability.")
    g_wrong = grade_question_response(fake_q, "TCP congestion window halves on packet drop.")
    assert g_para.points_earned >= 0.5 and g_para.is_correct
    assert g_wrong.points_earned == 0.0 and not g_wrong.is_correct

    # Batch 6 Smart Revision & SM-2 Flashcard review MUST NOT alter TopicMastery
    rev_art = generate_or_get_revision(db, vstore, user.id, subject_id=subj.id, topic_id=acid_topic_id, mode="flashcards")
    cards = json.loads(rev_art.content_json).get("cards", [])
    assert not rev_art.insufficient_evidence and cards
    rev_art2 = generate_or_get_revision(db, vstore, user.id, subject_id=subj.id, topic_id=acid_topic_id, mode="flashcards")
    assert rev_art2.id == rev_art.id  # Cached persistence check

    record_flashcard_review(
        db, user.id,
        card_key=cards[0]["card_key"], front=cards[0]["front"], back=cards[0]["back"],
        confidence_label="needs_revision", topic_id=acid_topic_id, artifact_id=rev_art.id,
    )
    # Completing a study task updates completion ONLY, not mastery
    if plan_tasks:
        mark_study_task_completed(db, user.id, plan_tasks[0].id)
    masteries = db.query(TopicMastery).filter(TopicMastery.user_id == user.id).all()
    assert masteries and all(m.mastery_status == "not_assessed" and m.mastery_score is None for m in masteries)
