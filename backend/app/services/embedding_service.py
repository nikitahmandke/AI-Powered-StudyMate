"""Shared BGE-small LoRA embedding service and ChromaDB tenant-isolated indexing."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.db.chroma_client import StudyMateVectorStore
from app.db.models import Document, DocumentChunk
from app.services.model_loader import get_model_manager


def embed_texts(texts: list[str], batch_size: int = 16, max_length: int = 256) -> list[list[float]]:
    """Compute L2-normalized 384-d embeddings via shared fine-tuned BGE-small LoRA."""
    if not texts:
        return []
    import torch
    import torch.nn.functional as F

    tok, model = get_model_manager().get_embedder()
    vectors: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            out = model(**enc)
            cls_emb = F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1).cpu().numpy()
            vectors.append(cls_emb)
    stacked = np.vstack(vectors)
    return stacked.tolist()


def build_chunk_ref_label(chunk: DocumentChunk, doc_format: str) -> str:
    if chunk.start_sec is not None:
        mins, secs = divmod(max(0, int(chunk.start_sec)), 60)
        hrs, mins = divmod(mins, 60)
        ts = f"{hrs}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"
        if getattr(chunk, "source_modality", "text") == "video_slide_ocr":
            return f"Slide @ {ts}"
        return f"@ {ts}"
    if chunk.page_number is not None:
        return f"Image p. {chunk.page_number}" if doc_format == "image" else f"p. {chunk.page_number}"
    if chunk.slide_number is not None:
        return f"Slide {chunk.slide_number}"
    if chunk.section_title:
        return f"Sec. {chunk.section_title}"
    return f"Chunk {chunk.chunk_index + 1}"


def index_document_chunks(
    db: Session,
    vector_store: StudyMateVectorStore,
    document_id: str,
    user_id: str,
) -> dict[str, Any]:
    """Embed and upsert a document's SQLite chunks into user-isolated ChromaDB."""
    doc = db.get(Document, document_id)
    if doc is None or doc.user_id != user_id:
        raise PermissionError("Document not found or unauthorized user access.")

    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id, DocumentChunk.user_id == user_id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )
    if not chunks:
        return {"document_id": document_id, "indexed_chunks": 0}

    texts = [c.text_content for c in chunks]
    embeddings = embed_texts(texts)

    ids: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for c in chunks:
        ids.append(c.chroma_id)
        meta: dict[str, Any] = {
            "user_id": user_id,
            "doc_id": doc.id,
            "subject_id": doc.subject_id or "unassigned",
            "material_type": doc.material_type,
            "doc_format": doc.doc_format,
            "source_filename": doc.original_filename,
            "ref_label": build_chunk_ref_label(c, doc.doc_format),
            "chunk_idx": int(c.chunk_index),
            "content_hash": hashlib.sha256(c.text_content.encode("utf-8")).hexdigest()[:16],
            "source_modality": getattr(c, "source_modality", "text") or "text",
        }
        if c.page_number is not None:
            meta["page_number"] = int(c.page_number)
        if c.start_sec is not None:
            meta["start_sec"] = float(c.start_sec)
        if c.end_sec is not None:
            meta["end_sec"] = float(c.end_sec)
        if getattr(doc, "source_url", None):
            meta["source_url"] = str(doc.source_url)
        metadatas.append(meta)

    vector_store.upsert_chunks(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    doc.status = "indexed"
    db.commit()
    return {"document_id": doc.id, "indexed_chunks": len(chunks), "embeddings": embeddings}
