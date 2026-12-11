"""Persistent background task executor and Server-Sent Events (SSE) progress streamer."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from typing import Any, Callable, Iterator
import uuid

from sqlalchemy.orm import Session, sessionmaker

from app.agents.graph import invoke_studymate_workflow
from app.db.chroma_client import StudyMateVectorStore
from app.db.models import BackgroundJob
from app.db.session import SessionLocal
from app.services.quiz_service import generate_topic_quiz


class StudyMateJobManager:
    """Bounded CPU-safe ThreadPoolExecutor backed by SQLite BackgroundJob rows and SSE notifications."""

    def __init__(self, max_workers: int = 4) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="studymate-job")
        self._cond_lock = threading.Lock()
        self._conditions: dict[str, threading.Condition] = defaultdict(threading.Condition)
        self._cancel_flags: dict[str, threading.Event] = defaultdict(threading.Event)

    def recover_stale_jobs(self, session_factory: sessionmaker = SessionLocal) -> int:
        """Recover orphaned queued/running jobs and 'processing' docs after an unexpected server restart."""
        from app.db.models import Document

        recovered = 0
        with session_factory() as db:
            stale_jobs = db.query(BackgroundJob).filter(BackgroundJob.status.in_(["queued", "running"])).all()
            for j in stale_jobs:
                j.status = "failed"
                j.progress_pct = 100.0
                j.current_step = "interrupted_by_restart"
                if not j.error_message:
                    j.error_message = "Task was interrupted by a server restart. Click Retry to re-run."
                recovered += 1
            stale_docs = db.query(Document).filter(Document.status == "processing").all()
            for d in stale_docs:
                d.status = "failed"
            if recovered or stale_docs:
                db.commit()
        return recovered

    def is_cancelled(self, job_id: str) -> bool:
        with self._cond_lock:
            ev = self._cancel_flags.get(job_id)
            return bool(ev and ev.is_set())

    def request_cancel(self, db: Session, user_id: str, job_id: str) -> BackgroundJob:
        job = db.get(BackgroundJob, job_id)
        if job is None or job.user_id != user_id:
            raise PermissionError("Background job not found.")
        with self._cond_lock:
            self._cancel_flags[job_id].set()
        if job.status in {"queued", "running"}:
            self._update_job(
                db,
                job_id,
                status="cancelled",
                progress_pct=job.progress_pct,
                current_step="cancelled_by_user",
                error_message="Job cancelled by user.",
            )
            db.refresh(job)
        return job

    def _notify(self, job_id: str) -> None:
        with self._cond_lock:
            cond = self._conditions[job_id]
        with cond:
            cond.notify_all()

    def _update_job(
        self,
        db: Session,
        job_id: str,
        *,
        status: str | None = None,
        progress_pct: float | None = None,
        current_step: str | None = None,
        result: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        job = db.get(BackgroundJob, job_id)
        if job is None:
            return
        if status is not None:
            job.status = status
        if progress_pct is not None:
            job.progress_pct = progress_pct
        if current_step is not None:
            job.current_step = current_step
        if result is not None:
            job.result_json = json.dumps(result, default=str)
        if error_message is not None:
            job.error_message = error_message
        db.commit()
        self._notify(job_id)

    def mark_thread_job_completed(
        self,
        db: Session,
        user_id: str,
        thread_id: str,
        result: dict[str, Any],
    ) -> None:
        """Update any waiting_hitl job associated with thread_id after HITL resume finishes."""
        job = (
            db.query(BackgroundJob)
            .filter(
                BackgroundJob.user_id == user_id,
                BackgroundJob.thread_id == thread_id,
                BackgroundJob.status == "waiting_hitl",
            )
            .order_by(BackgroundJob.created_at.desc())
            .first()
        )
        if job is not None:
            self._update_job(
                db,
                job.id,
                status="completed",
                progress_pct=100.0,
                current_step="hitl_resolved",
                result=result,
            )

    def submit_ingestion_job(
        self,
        *,
        db: Session,
        user_id: str,
        initial_state: dict[str, Any],
        thread_id: str,
        session_factory: sessionmaker = SessionLocal,
        vector_store_factory: Callable[[], StudyMateVectorStore] = StudyMateVectorStore,
        checkpoint_db_path: str | None = None,
    ) -> BackgroundJob:
        retry_params = {
            "file_path": initial_state.get("file_path"),
            "original_filename": initial_state.get("original_filename"),
            "subject_id": initial_state.get("subject_id"),
            "syllabus_id": initial_state.get("syllabus_id"),
            "prefer_handwritten": bool(initial_state.get("prefer_handwritten", False)),
            "ocr_mode": str(initial_state.get("ocr_mode") or "fast"),
            "page_start": initial_state.get("page_start"),
            "page_end": initial_state.get("page_end"),
            "auto_generate_quiz": bool(initial_state.get("auto_generate_quiz", False)),
            "daily_hours": float(initial_state.get("daily_hours", 2.0)),
            "document_id": initial_state.get("document_id"),
        }
        job = BackgroundJob(
            id=str(uuid.uuid4()),
            user_id=user_id,
            job_type="ingestion",
            status="queued",
            progress_pct=5.0,
            current_step="queued_for_ocr_and_agents",
            thread_id=thread_id,
            result_json=json.dumps({"retry_params": retry_params}),
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        job_id = job.id

        def _worker() -> None:
            from pathlib import Path
            from app.services.ingestion_pipeline import ingest_local_document
            from app.services.ocr_router import ExtractionCancelledError

            with session_factory() as worker_db:
                vstore = vector_store_factory()
                try:
                    latest_telemetry: dict[str, Any] | None = None

                    def _prog(pct: float, step: str, telemetry: dict[str, Any] | None = None) -> None:
                        nonlocal latest_telemetry
                        if telemetry is not None:
                            latest_telemetry = telemetry
                            self._update_job(
                                worker_db,
                                job_id,
                                status="running",
                                progress_pct=pct,
                                current_step=step,
                                result={"retry_params": retry_params, "telemetry": telemetry},
                            )
                        else:
                            self._update_job(worker_db, job_id, status="running", progress_pct=pct, current_step=step)

                    def _chk() -> bool:
                        return self.is_cancelled(job_id)

                    if _chk():
                        raise ExtractionCancelledError("Cancelled before starting.")

                    work_state = dict(initial_state)
                    # Run heavy OCR/extraction OUTSIDE any SQLite workflow lock so live progress & cancel work immediately
                    if not work_state.get("document_id") and work_state.get("file_path"):
                        self._update_job(
                            worker_db,
                            job_id,
                            status="running",
                            progress_pct=10.0,
                            current_step="extracting_document_and_running_ocr",
                        )
                        ing = ingest_local_document(
                            db=worker_db,
                            user_id=user_id,
                            file_path=Path(work_state["file_path"]),
                            original_filename=work_state.get("original_filename"),
                            subject_id=work_state.get("subject_id"),
                            prefer_handwritten=bool(work_state.get("prefer_handwritten", False)),
                            ocr_mode=str(work_state.get("ocr_mode") or "fast"),
                            page_start=work_state.get("page_start"),
                            page_end=work_state.get("page_end"),
                            progress_cb=_prog,
                            cancel_check=_chk,
                        )
                        if ing.status == "failed":
                            self._update_job(
                                worker_db,
                                job_id,
                                status="failed",
                                progress_pct=100.0,
                                current_step="failed",
                                result={"retry_params": retry_params, "document_id": ing.document_id},
                                error_message=ing.error_message or "Document extraction produced no usable content.",
                            )
                            return
                        work_state["document_id"] = ing.document_id
                        work_state["organization_result"] = {
                            "status": ing.status,
                            "doc_format": ing.doc_format,
                            "chunk_count": ing.chunk_count,
                            "ocr_used": ing.ocr_used,
                            "distilbert_subject": ing.classification.predicted_subject if ing.classification else None,
                            "distilbert_conf": ing.classification.confidence if ing.classification else 0.0,
                        }

                    if _chk():
                        raise ExtractionCancelledError("Cancelled before agent indexing.")

                    self._update_job(
                        worker_db,
                        job_id,
                        status="running",
                        progress_pct=75.0,
                        current_step="checking_duplicates_indexing_and_mapping",
                    )
                    res = invoke_studymate_workflow(
                        initial_state=work_state,
                        thread_id=thread_id,
                        db=worker_db,
                        vector_store=vstore,
                        checkpoint_db_path=checkpoint_db_path,
                    )
                    st = res["state"]
                    payload = {
                        "retry_params": retry_params,
                        "telemetry": latest_telemetry,
                        "interrupted": res["interrupted"],
                        "next_nodes": res["next_nodes"],
                        "document_id": st.get("document_id"),
                        "duplicate_result": st.get("duplicate_result"),
                        "coverage_event": st.get("coverage_event"),
                        "plan_updated": st.get("plan_updated", False),
                        "plan_summary": st.get("plan_summary"),
                        "generated_quiz": st.get("generated_quiz"),
                        "agent_trace": st.get("agent_trace", []),
                    }
                    if res["interrupted"]:
                        self._update_job(
                            worker_db,
                            job_id,
                            status="waiting_hitl",
                            progress_pct=60.0,
                            current_step="awaiting_duplicate_confirmation",
                            result=payload,
                        )
                    elif st.get("error_message") and not st.get("document_id"):
                        self._update_job(
                            worker_db,
                            job_id,
                            status="failed",
                            progress_pct=100.0,
                            current_step="failed",
                            result=payload,
                            error_message=st.get("error_message"),
                        )
                    else:
                        self._update_job(
                            worker_db,
                            job_id,
                            status="completed",
                            progress_pct=100.0,
                            current_step="completed",
                            result=payload,
                            error_message=st.get("error_message"),
                        )
                except ExtractionCancelledError as exc:
                    self._update_job(
                        worker_db,
                        job_id,
                        status="cancelled",
                        progress_pct=100.0,
                        current_step="cancelled_by_user",
                        result={"retry_params": retry_params},
                        error_message=str(exc),
                    )
                except Exception as exc:
                    self._update_job(
                        worker_db,
                        job_id,
                        status="failed",
                        progress_pct=100.0,
                        current_step="failed",
                        result={"retry_params": retry_params},
                        error_message=str(exc),
                    )

        self._executor.submit(_worker)
        return job

    def submit_quiz_job(
        self,
        *,
        db: Session,
        user_id: str,
        topic_id: str | None,
        subject_id: str | None,
        difficulty: str,
        quiz_type: str,
        num_questions: int,
        unit_number: int | None = None,
        document_ids: list[str] | None = None,
        session_factory: sessionmaker = SessionLocal,
        vector_store_factory: Callable[[], StudyMateVectorStore] = StudyMateVectorStore,
    ) -> BackgroundJob:
        thread_id = f"quiz_{uuid.uuid4().hex[:12]}"
        job = BackgroundJob(
            id=str(uuid.uuid4()),
            user_id=user_id,
            job_type="quiz_generation",
            status="queued",
            progress_pct=5.0,
            current_step="queued_for_quiz_generation",
            thread_id=thread_id,
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        job_id = job.id

        def _worker() -> None:
            with session_factory() as worker_db:
                vstore = vector_store_factory()
                try:
                    self._update_job(
                        worker_db,
                        job_id,
                        status="running",
                        progress_pct=35.0,
                        current_step="generating_grounded_questions",
                    )
                    summary = generate_topic_quiz(
                        db=worker_db,
                        vector_store=vstore,
                        user_id=user_id,
                        topic_id=topic_id,
                        subject_id=subject_id,
                        unit_number=unit_number,
                        document_ids=document_ids,
                        difficulty=difficulty,
                        quiz_type=quiz_type,
                        num_questions=num_questions,
                    )
                    self._update_job(
                        worker_db,
                        job_id,
                        status="completed",
                        progress_pct=100.0,
                        current_step="completed",
                        result={
                            "quiz_id": summary.quiz_id,
                            "topic_id": summary.topic_id,
                            "difficulty": summary.difficulty,
                            "quiz_type": summary.quiz_type,
                            "question_count": summary.question_count,
                            "fallback_used_count": summary.fallback_used_count,
                        },
                    )
                except ExtractionCancelledError as exc:
                    self._update_job(
                        worker_db,
                        job_id,
                        status="cancelled",
                        progress_pct=100.0,
                        current_step="cancelled_by_user",
                        result={"retry_params": retry_params},
                        error_message=str(exc),
                    )
                except Exception as exc:
                    self._update_job(
                        worker_db,
                        job_id,
                        status="failed",
                        progress_pct=100.0,
                        current_step="failed",
                        result={"retry_params": retry_params},
                        error_message=str(exc),
                    )

        self._executor.submit(_worker)
        return job

    def submit_transcription_job(
        self,
        *,
        db: Session,
        user_id: str,
        media_path: str,
        original_filename: str,
        doc_format: str,
        subject_id: str | None,
        syllabus_id: str | None,
        model_size: str = "base",
        language: str | None = None,
        extract_video_slides: bool = False,
        daily_hours: float = 2.0,
        session_factory: sessionmaker = SessionLocal,
        vector_store_factory: Callable[[], StudyMateVectorStore] = StudyMateVectorStore,
        checkpoint_db_path: str | None = None,
        storage_dir: str | None = None,
    ) -> BackgroundJob:
        thread_id = f"media_{uuid.uuid4().hex[:14]}"
        retry_params = {
            "media_path": media_path,
            "original_filename": original_filename,
            "doc_format": doc_format,
            "subject_id": subject_id,
            "syllabus_id": syllabus_id,
            "model_size": model_size,
            "language": language,
            "extract_video_slides": extract_video_slides,
            "daily_hours": daily_hours,
            "storage_dir": storage_dir,
        }
        job = BackgroundJob(
            id=str(uuid.uuid4()),
            user_id=user_id,
            job_type="media_transcription",
            status="queued",
            progress_pct=4.0,
            current_step="queued_for_whisper_transcription",
            thread_id=thread_id,
            result_json=json.dumps({"retry_params": retry_params}),
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        job_id = job.id

        def _worker() -> None:
            from pathlib import Path
            from app.services.transcription_service import TranscriptionCancelledError, transcribe_lecture_media
            from app.services.video_frame_service import extract_video_slide_ocr_units
            from app.services.youtube_service import create_transcript_document

            with session_factory() as worker_db:
                vstore = vector_store_factory()
                try:
                    latest_telemetry: dict[str, Any] | None = None

                    def _prog(pct: float, step: str, telemetry: dict[str, Any] | None = None) -> None:
                        nonlocal latest_telemetry
                        if telemetry is not None:
                            latest_telemetry = telemetry
                            self._update_job(
                                worker_db,
                                job_id,
                                status="running",
                                progress_pct=pct,
                                current_step=step,
                                result={"retry_params": retry_params, "telemetry": telemetry},
                            )
                        else:
                            self._update_job(worker_db, job_id, status="running", progress_pct=pct, current_step=step)

                    def _chk() -> bool:
                        return self.is_cancelled(job_id)

                    self._update_job(
                        worker_db,
                        job_id,
                        status="running",
                        progress_pct=8.0,
                        current_step=f"preparing_{model_size}_whisper",
                    )
                    tr = transcribe_lecture_media(
                        Path(media_path),
                        model_size=model_size,
                        language=language,
                        progress_cb=_prog,
                        cancel_check=_chk,
                    )
                    all_units = list(tr.units)
                    slide_cnt = 0
                    if extract_video_slides and doc_format == "video" and not _chk():
                        self._update_job(
                            worker_db,
                            job_id,
                            status="running",
                            progress_pct=75.0,
                            current_step="extracting_presentation_slides_ocr",
                        )
                        slide_units = extract_video_slide_ocr_units(
                            Path(media_path),
                            progress_cb=_prog,
                            cancel_check=_chk,
                        )
                        slide_cnt = len(slide_units)
                        all_units.extend(slide_units)

                    if _chk():
                        raise TranscriptionCancelledError("Cancelled before indexing.")

                    self._update_job(
                        worker_db,
                        job_id,
                        status="running",
                        progress_pct=86.0,
                        current_step="creating_timestamped_chunks_and_running_agents",
                    )
                    doc = create_transcript_document(
                        db=worker_db,
                        user_id=user_id,
                        subject_id=subject_id,
                        title=original_filename,
                        doc_format=doc_format,
                        units=all_units,
                        media_duration_sec=tr.duration_sec,
                        transcript_language=tr.detected_language,
                        transcript_source=f"whisper_{tr.model_size}",
                        storage_dir=Path(storage_dir) if storage_dir else None,
                        media_meta={
                            "media_file_path": media_path,
                            "whisper_model": tr.model_size,
                            "language_probability": tr.language_probability,
                            "spoken_segment_count": len(tr.segments),
                            "visual_slide_count": slide_cnt,
                        },
                    )
                    # Preserve actual binary media path cleanly for playable citation fallback
                    doc.storage_path = media_path
                    worker_db.commit()

                    initial_state = {
                        "user_id": user_id,
                        "thread_id": thread_id,
                        "workflow_type": "ingestion",
                        "document_id": doc.id,
                        "subject_id": subject_id,
                        "syllabus_id": syllabus_id,
                        "daily_hours": daily_hours,
                        "hop_count": 0,
                        "max_hops": 10,
                        "agent_trace": [],
                        "inter_agent_messages": [],
                    }
                    res = invoke_studymate_workflow(
                        initial_state=initial_state,
                        thread_id=thread_id,
                        db=worker_db,
                        vector_store=vstore,
                        checkpoint_db_path=checkpoint_db_path,
                    )
                    st = res["state"]
                    payload = {
                        "retry_params": retry_params,
                        "document_id": st.get("document_id", doc.id),
                        "detected_language": tr.detected_language,
                        "duration_sec": tr.duration_sec,
                        "visual_slide_count": slide_cnt,
                        "interrupted": res["interrupted"],
                        "duplicate_result": st.get("duplicate_result"),
                        "coverage_event": st.get("coverage_event"),
                        "plan_updated": st.get("plan_updated", False),
                        "agent_trace": st.get("agent_trace", []),
                    }
                    if res["interrupted"]:
                        self._update_job(
                            worker_db,
                            job_id,
                            status="waiting_hitl",
                            progress_pct=92.0,
                            current_step="awaiting_duplicate_confirmation",
                            result=payload,
                        )
                    else:
                        self._update_job(
                            worker_db,
                            job_id,
                            status="completed",
                            progress_pct=100.0,
                            current_step="completed",
                            result=payload,
                        )
                except TranscriptionCancelledError as exc:
                    self._update_job(
                        worker_db,
                        job_id,
                        status="cancelled",
                        progress_pct=100.0,
                        current_step="cancelled_by_user",
                        result={"retry_params": retry_params},
                        error_message=str(exc),
                    )
                except Exception as exc:
                    self._update_job(
                        worker_db,
                        job_id,
                        status="failed",
                        progress_pct=100.0,
                        current_step="failed",
                        result={"retry_params": retry_params},
                        error_message=str(exc),
                    )

        self._executor.submit(_worker)
        return job

    def submit_revision_job(
        self,
        *,
        db: Session,
        user_id: str,
        payload: dict[str, Any],
        session_factory: sessionmaker,
        vector_store_factory: Callable[[], Any],
    ) -> BackgroundJob:
        """Execute Unit/Subject Smart Revision generation asynchronously with SSE topic progress."""
        job_id = str(uuid.uuid4())
        thread_id = f"rev_{uuid.uuid4().hex[:14]}"
        job = BackgroundJob(
            id=job_id,
            user_id=user_id,
            job_type="revision_generation",
            status="queued",
            progress_pct=5.0,
            current_step="queued_for_revision_generation",
            thread_id=thread_id,
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        def _worker() -> None:
            from app.services.revision_service import generate_or_get_revision

            with session_factory() as wdb:
                vs = vector_store_factory()
                try:
                    self._update_job(wdb, job_id, status="running", progress_pct=8.0, current_step="preparing_topics")

                    def _on_prog(pct: float, step: str) -> None:
                        self._update_job(
                            wdb,
                            job_id,
                            status="running",
                            progress_pct=min(94.0, max(10.0, float(pct))),
                            current_step=step,
                        )

                    art = generate_or_get_revision(
                        db=wdb,
                        vector_store=vs,
                        user_id=user_id,
                        subject_id=payload.get("subject_id"),
                        topic_id=payload.get("topic_id"),
                        unit_number=payload.get("unit_number"),
                        document_ids=payload.get("document_ids"),
                        scope=payload.get("scope", "topic"),
                        mode=payload.get("mode", "summary"),
                        force_refresh=bool(payload.get("force_refresh", False)),
                        progress_cb=_on_prog,
                    )
                    self._update_job(
                        wdb,
                        job_id,
                        status="completed",
                        progress_pct=100.0,
                        current_step="completed",
                        result={"artifact_id": art.id},
                    )
                except Exception as exc:
                    self._update_job(
                        wdb,
                        job_id,
                        status="failed",
                        progress_pct=100.0,
                        current_step="failed",
                        error_message=str(exc),
                    )

        self._executor.submit(_worker)
        return job

    def stream_sse_events(
        self,
        *,
        job_id: str,
        user_id: str,
        session_factory: sessionmaker = SessionLocal,
        max_wait_seconds: float = 300.0,
    ) -> Iterator[str]:
        """Yield Server-Sent Event frames for a user-owned job until terminal state or timeout."""
        terminal = {"waiting_hitl", "completed", "failed", "cancelled"}
        last_signature: tuple[str, float, str] | None = None
        elapsed = 0.0

        with self._cond_lock:
            cond = self._conditions[job_id]

        while elapsed < max_wait_seconds:
            with session_factory() as db:
                job = db.get(BackgroundJob, job_id)
                if job is None or job.user_id != user_id:
                    yield f"event: error\ndata: {json.dumps({'detail': 'Job not found'})}\n\n"
                    return
                sig = (job.status, float(job.progress_pct), job.current_step)
                payload = {
                    "job_id": job.id,
                    "job_type": job.job_type,
                    "status": job.status,
                    "progress_pct": job.progress_pct,
                    "current_step": job.current_step,
                    "thread_id": job.thread_id,
                    "result": json.loads(job.result_json) if job.result_json else None,
                    "error_message": job.error_message,
                }
            if sig != last_signature:
                last_signature = sig
                ev_name = "done" if sig[0] in terminal else "progress"
                yield f"event: {ev_name}\ndata: {json.dumps(payload)}\n\n"
                if sig[0] in terminal:
                    return
            with cond:
                cond.wait(timeout=0.25)
            elapsed += 0.25


_JOB_MANAGER = StudyMateJobManager()


def get_job_manager() -> StudyMateJobManager:
    return _JOB_MANAGER
