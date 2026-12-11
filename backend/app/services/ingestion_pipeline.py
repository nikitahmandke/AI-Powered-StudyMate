"""Phase 4 Unified Document Ingestion Pipeline (Validation -> Extraction/OCR -> Cleaning/Chunking -> Classification -> SQLite)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable, Optional

from sqlalchemy.orm import Session

from app.db.chroma_client import StudyMateVectorStore
from app.db.models import Document, DocumentChunk, Syllabus, TopicMapping
from app.services.classifier_service import ClassificationResult, classify_material_text
from app.services.doc_processor import extract_document
from app.services.embedding_service import index_document_chunks
from app.services.file_validator import FileValidationError, validate_document_file
from app.services.ocr_router import ExtractionCancelledError
from app.services.text_chunker import ExtractedUnit, chunk_extracted_units


def _pick_classification_sample(chunks) -> str:
    """Select evenly spaced representative content chunks rather than cover/intro slides alone."""
    rich = [c.text for c in chunks if len(c.text.strip()) >= 80]
    pool = rich if len(rich) >= 3 else [c.text for c in chunks]
    if len(pool) <= 4:
        chosen = pool
    else:
        idxs = sorted({0, len(pool) // 3, (2 * len(pool)) // 3, len(pool) - 1})
        chosen = [pool[i] for i in idxs]
    return "\n".join(chosen)


@dataclass
class IngestionSummary:
    document_id: str
    status: str
    doc_format: str
    sha256_hash: str
    chunk_count: int
    ocr_used: bool
    ocr_avg_confidence: Optional[float]
    classification: Optional[ClassificationResult] = None
    warnings: list[str] = field(default_factory=list)
    error_message: Optional[str] = None


def ingest_local_document(
    db: Session,
    user_id: str,
    file_path: Path,
    original_filename: Optional[str] = None,
    subject_id: Optional[str] = None,
    prefer_handwritten: bool = False,
    ocr_mode: str = "fast",
    page_start: Optional[int] = None,
    page_end: Optional[int] = None,
    progress_cb: Optional[Callable[..., None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> IngestionSummary:
    """Validate, extract, OCR, clean, chunk, classify, and persist a study document into SQLite."""
    fname = original_filename or file_path.name
    try:
        vinfo = validate_document_file(file_path, original_filename=fname)
    except FileValidationError as exc:
        doc = Document(
            user_id=user_id,
            subject_id=subject_id,
            original_filename=fname,
            storage_path=str(file_path),
            mime_type="application/octet-stream",
            doc_format="invalid",
            sha256_hash="invalid",
            status="failed",
        )
        db.add(doc)
        db.commit()
        return IngestionSummary(
            document_id=doc.id,
            status="failed",
            doc_format="invalid",
            sha256_hash="invalid",
            chunk_count=0,
            ocr_used=False,
            ocr_avg_confidence=None,
            error_message=str(exc),
        )

    doc = Document(
        user_id=user_id,
        subject_id=subject_id,
        original_filename=fname,
        storage_path=str(file_path),
        mime_type=vinfo.mime_type,
        doc_format=vinfo.doc_format,
        sha256_hash=vinfo.sha256_hash,
        status="processing",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    try:
        extracted = extract_document(
            file_path,
            vinfo.doc_format,
            prefer_handwritten=prefer_handwritten,
            ocr_mode=ocr_mode,
            page_start=page_start,
            page_end=page_end,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        min_chars = 3 if vinfo.doc_format == "image" else 25
        chunks = chunk_extracted_units(extracted.units, min_chunk_chars=min_chars)
        warnings = list(extracted.warnings)
        if extracted.low_confidence_warning:
            warnings.append("Low OCR confidence detected; please review extracted text.")

        if not chunks:
            doc.status = "failed"
            doc.ocr_used = extracted.ocr_used
            doc.ocr_avg_confidence = extracted.ocr_avg_confidence
            db.commit()
            return IngestionSummary(
                document_id=doc.id,
                status="failed",
                doc_format=vinfo.doc_format,
                sha256_hash=vinfo.sha256_hash,
                chunk_count=0,
                ocr_used=extracted.ocr_used,
                ocr_avg_confidence=extracted.ocr_avg_confidence,
                warnings=warnings,
                error_message="No usable text chunks could be extracted from document.",
            )

        combined_sample = _pick_classification_sample(chunks)
        cls_res = classify_material_text(
            text=combined_sample,
            doc_format=vinfo.doc_format,
            filename=fname,
            ocr_used=extracted.ocr_used,
        )
        if cls_res.low_confidence_warning:
            warnings.append(
                f"Low classification confidence ({cls_res.confidence:.2f} for '{cls_res.predicted_subject}')."
            )

        for c in chunks:
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    user_id=user_id,
                    chunk_index=c.chunk_index,
                    page_number=c.page_number,
                    slide_number=c.slide_number,
                    section_title=c.section_title,
                    start_sec=c.start_sec,
                    end_sec=c.end_sec,
                    source_modality=c.source_modality,
                    ocr_confidence=c.ocr_confidence,
                    text_content=c.text,
                    token_count=c.token_count,
                    chroma_id=f"{doc.id}_c{c.chunk_index:04d}",
                )
            )

        doc.material_type = f"{cls_res.material_type}:{cls_res.predicted_subject}"
        doc.classification_confidence = cls_res.confidence
        doc.ocr_used = extracted.ocr_used
        doc.ocr_avg_confidence = extracted.ocr_avg_confidence
        if prefer_handwritten and doc.doc_format in {"image", "pdf"} and not doc.transcript_source:
            doc.transcript_source = "ocr_handwritten"
        if extracted.ocr_line_details or extracted.page_or_slide_count:
            doc.media_meta_json = json.dumps(
                {
                    "page_or_slide_count": extracted.page_or_slide_count,
                    "ocr_line_details": extracted.ocr_line_details,
                },
                ensure_ascii=False,
            )
        doc.status = "extracted"
        db.commit()

        return IngestionSummary(
            document_id=doc.id,
            status="extracted",
            doc_format=vinfo.doc_format,
            sha256_hash=vinfo.sha256_hash,
            chunk_count=len(chunks),
            ocr_used=extracted.ocr_used,
            ocr_avg_confidence=extracted.ocr_avg_confidence,
            classification=cls_res,
            warnings=warnings,
        )
    except ExtractionCancelledError as exc:
        doc.status = "cancelled"
        db.commit()
        raise
    except Exception as exc:
        doc.status = "failed"
        db.commit()
        return IngestionSummary(
            document_id=doc.id,
            status="failed",
            doc_format=vinfo.doc_format,
            sha256_hash=vinfo.sha256_hash,
            chunk_count=0,
            ocr_used=False,
            ocr_avg_confidence=None,
            error_message=str(exc),
        )


def reindex_user_documents(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    doc_ids: list[str] | None = None,
) -> dict:
    """Safely re-extract, re-chunk, re-classify, and re-index user documents in-place without losing user history."""
    q = db.query(Document).filter(Document.user_id == user_id, Document.status.notin_(["failed", "discarded"]))
    if doc_ids:
        q = q.filter(Document.id.in_(doc_ids))
    docs = q.order_by(Document.created_at.asc()).all()

    reindexed: list[dict] = []
    skipped: list[dict] = []

    for doc in docs:
        if doc.doc_format in {"youtube", "transcript", "audio", "video"}:
            # Normalize, clean promo tails & translate Hindi/Hinglish stored chunks in-place without re-uploading!
            existing_chunks = (
                db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc.id, DocumentChunk.user_id == user_id)
                .order_by(DocumentChunk.chunk_index.asc())
                .all()
            )
            if not existing_chunks:
                skipped.append({"document_id": doc.id, "filename": doc.original_filename, "reason": "no_chunks"})
                continue
            from app.services.multilingual_service import (
                detect_script_language,
                translate_hi_to_en_text,
                unload_translator,
            )
            from app.services.youtube_service import clean_and_punctuate_caption_text, is_low_value_promo_segment

            meta_obj = {}
            if doc.media_meta_json:
                try:
                    meta_obj = json.loads(doc.media_meta_json)
                except json.JSONDecodeError:
                    meta_obj = {}
            orig_blocks = meta_obj.get("original_blocks") or []
            edited_units: list[dict] = []
            try:
                for idx_c, ch in enumerate(existing_chunks):
                    base_txt = (
                        orig_blocks[idx_c]["original_text"]
                        if idx_c < len(orig_blocks) and orig_blocks[idx_c].get("original_text")
                        else ch.text_content
                    )
                    # Strip leading synthetic section line ("Transcript 00:10\n...") before cleaning
                    body_lines = base_txt.splitlines()
                    if len(body_lines) > 1 and body_lines[0].startswith("Transcript "):
                        base_txt = "\n".join(body_lines[1:])
                    if is_low_value_promo_segment(base_txt):
                        continue
                    norm_txt = clean_and_punctuate_caption_text(base_txt)
                    if detect_script_language(norm_txt) in {"hi", "hi-en"}:
                        en_txt = clean_and_punctuate_caption_text(translate_hi_to_en_text(norm_txt))
                        if len(orig_blocks) <= idx_c:
                            orig_blocks.append(
                                {
                                    "ref_label": ch.section_title or "",
                                    "start_sec": ch.start_sec,
                                    "end_sec": ch.end_sec,
                                    "original_text": base_txt,
                                    "translated_text": en_txt,
                                }
                            )
                        norm_txt = en_txt or norm_txt
                    edited_units.append(
                        {
                            "section_title": ch.section_title,
                            "start_sec": ch.start_sec,
                            "end_sec": ch.end_sec,
                            "source_modality": ch.source_modality or "text",
                            "text": norm_txt,
                        }
                    )
            finally:
                unload_translator()

            if not edited_units:
                skipped.append({"document_id": doc.id, "filename": doc.original_filename, "reason": "no_educational_chunks"})
                continue
            if orig_blocks:
                meta_obj["original_blocks"] = orig_blocks
                meta_obj["translated_to_english"] = True
                doc.media_meta_json = json.dumps(meta_obj, ensure_ascii=False)
                db.commit()
            res_upd = update_document_extracted_text_and_reindex(
                db=db,
                vector_store=vector_store,
                doc_id=doc.id,
                user_id=user_id,
                edited_units=edited_units,
            )
            reindexed.append(
                {
                    "document_id": doc.id,
                    "filename": doc.original_filename,
                    "chunks": res_upd["indexed_chunks"],
                    "material_type": res_upd["material_type"],
                    "classification_confidence": doc.classification_confidence,
                }
            )
            continue

        fpath = Path(doc.storage_path)
        if not fpath.exists():
            skipped.append({"document_id": doc.id, "filename": doc.original_filename, "reason": "file_missing_on_disk"})
            continue

        extracted = extract_document(fpath, doc.doc_format, prefer_handwritten=(doc.doc_format == "image"))
        min_chars = 3 if doc.doc_format == "image" else 25
        chunks = chunk_extracted_units(extracted.units, min_chunk_chars=min_chars)
        if not chunks:
            skipped.append({"document_id": doc.id, "filename": doc.original_filename, "reason": "no_chunks"})
            continue

        # Remove old chunk links and vectors safely
        old_chunk_ids = [r[0] for r in db.query(DocumentChunk.id).filter(DocumentChunk.document_id == doc.id).all()]
        if old_chunk_ids:
            db.query(TopicMapping).filter(TopicMapping.chunk_id.in_(old_chunk_ids)).delete(synchronize_session=False)
            db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete(synchronize_session=False)
            db.flush()
        vector_store.delete_user_document(user_id=user_id, doc_id=doc.id)

        cls_res = classify_material_text(
            text=_pick_classification_sample(chunks),
            doc_format=doc.doc_format,
            filename=doc.original_filename,
            ocr_used=extracted.ocr_used,
        )
        for c in chunks:
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    user_id=user_id,
                    chunk_index=c.chunk_index,
                    page_number=c.page_number,
                    slide_number=c.slide_number,
                    section_title=c.section_title,
                    start_sec=c.start_sec,
                    end_sec=c.end_sec,
                    source_modality=c.source_modality,
                    ocr_confidence=c.ocr_confidence,
                    text_content=c.text,
                    token_count=c.token_count,
                    chroma_id=f"{doc.id}_c{c.chunk_index:04d}",
                )
            )

        doc.material_type = f"{cls_res.material_type}:{cls_res.predicted_subject}"
        doc.classification_confidence = cls_res.confidence
        doc.ocr_used = extracted.ocr_used
        doc.ocr_avg_confidence = extracted.ocr_avg_confidence
        if (doc.doc_format == "image") and not doc.transcript_source:
            doc.transcript_source = "ocr_handwritten"
        if extracted.ocr_line_details or extracted.page_or_slide_count:
            doc.media_meta_json = json.dumps(
                {
                    "page_or_slide_count": extracted.page_or_slide_count,
                    "ocr_line_details": extracted.ocr_line_details,
                },
                ensure_ascii=False,
            )
        doc.status = "extracted"
        db.commit()

        idx_res = index_document_chunks(db, vector_store, doc.id, user_id)
        reindexed.append(
            {
                "document_id": doc.id,
                "filename": doc.original_filename,
                "chunks": idx_res["indexed_chunks"],
                "material_type": doc.material_type,
                "classification_confidence": doc.classification_confidence,
            }
        )

    # Mark syllabi dirty and invalidate cached revision artifacts when materials change
    if reindexed:
        from app.services.revision_service import invalidate_revision_cache

        if hasattr(Syllabus, "coverage_dirty"):
            db.query(Syllabus).filter(Syllabus.user_id == user_id).update({"coverage_dirty": True})
        invalidate_revision_cache(db, user_id)
        db.commit()

    return {"reindexed_count": len(reindexed), "skipped_count": len(skipped), "reindexed": reindexed, "skipped": skipped}


def update_document_extracted_text_and_reindex(
    db: Session,
    vector_store: StudyMateVectorStore,
    doc_id: str,
    user_id: str,
    edited_units: list[dict],
) -> dict:
    """Safely replace extracted OCR/transcript text, re-chunk, re-embed in ChromaDB, and mark syllabus dirty."""
    doc = db.get(Document, doc_id)
    if doc is None or doc.user_id != user_id:
        raise PermissionError("Document not found or unauthorized access.")
    if not edited_units:
        raise ValueError("At least one edited text block is required.")

    units: list[ExtractedUnit] = []
    for idx, item in enumerate(edited_units):
        txt = str(item.get("text") or "").strip()
        if not txt:
            continue
        pno = item.get("page_number")
        s_sec = item.get("start_sec")
        e_sec = item.get("end_sec")
        mod = str(item.get("source_modality") or "text")
        if s_sec is not None:
            mins, secs = divmod(max(0, int(float(s_sec))), 60)
            ref_lbl = item.get("ref_label") or f"@ {mins:02d}:{secs:02d}"
        elif pno is not None:
            ref_lbl = item.get("ref_label") or (f"Image p. {int(pno)}" if doc.doc_format == "image" else f"p. {int(pno)}")
        else:
            ref_lbl = item.get("ref_label") or f"Section {idx + 1}"
        units.append(
            ExtractedUnit(
                text=txt,
                ref_label=str(ref_lbl),
                page_number=int(pno) if pno is not None else None,
                section_title=item.get("section_title"),
                ocr_used=bool(doc.ocr_used),
                ocr_confidence=item.get("ocr_confidence"),
                start_sec=float(s_sec) if s_sec is not None else None,
                end_sec=float(e_sec) if e_sec is not None else None,
                source_modality=mod,
            )
        )

    if not units:
        raise ValueError("Edited text contains no non-empty content.")

    min_chars = 3 if doc.doc_format in {"image", "youtube", "audio", "video"} else 15
    chunks = chunk_extracted_units(units, min_chunk_chars=min_chars)
    if not chunks:
        raise ValueError("Edited text could not form any valid chunks.")

    old_chunk_ids = [r[0] for r in db.query(DocumentChunk.id).filter(DocumentChunk.document_id == doc.id).all()]
    if old_chunk_ids:
        db.query(TopicMapping).filter(TopicMapping.chunk_id.in_(old_chunk_ids)).delete(synchronize_session=False)
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete(synchronize_session=False)
        db.flush()
    vector_store.delete_user_document(user_id=user_id, doc_id=doc.id)

    cls_res = classify_material_text(
        text=_pick_classification_sample(chunks),
        doc_format=doc.doc_format,
        filename=doc.original_filename,
        ocr_used=bool(doc.ocr_used),
    )
    for c in chunks:
        db.add(
            DocumentChunk(
                document_id=doc.id,
                user_id=user_id,
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                slide_number=c.slide_number,
                section_title=c.section_title,
                start_sec=c.start_sec,
                end_sec=c.end_sec,
                source_modality=c.source_modality,
                ocr_confidence=c.ocr_confidence,
                text_content=c.text,
                token_count=c.token_count,
                chroma_id=f"{doc.id}_c{c.chunk_index:04d}",
            )
        )

    meta_obj = {}
    if doc.media_meta_json:
        try:
            meta_obj = json.loads(doc.media_meta_json)
        except json.JSONDecodeError:
            meta_obj = {}
    meta_obj["user_edited"] = True
    doc.media_meta_json = json.dumps(meta_obj, ensure_ascii=False)
    doc.material_type = f"{cls_res.material_type}:{cls_res.predicted_subject}"
    doc.classification_confidence = cls_res.confidence
    doc.status = "extracted"
    db.commit()

    idx_res = index_document_chunks(db, vector_store, doc.id, user_id)
    from app.services.revision_service import invalidate_revision_cache

    if hasattr(Syllabus, "coverage_dirty"):
        db.query(Syllabus).filter(Syllabus.user_id == user_id).update({"coverage_dirty": True})
    invalidate_revision_cache(db, user_id, subject_id=doc.subject_id)
    db.commit()

    return {
        "document_id": doc.id,
        "indexed_chunks": idx_res["indexed_chunks"],
        "material_type": doc.material_type,
        "user_edited": True,
    }
