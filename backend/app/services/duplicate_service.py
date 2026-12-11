"""Exact (SHA-256) and semantic/partial (BGE-small) duplicate detection service."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy.orm import Session

from app.db.chroma_client import StudyMateVectorStore
from app.db.models import Document, DuplicateGroup
from app.services.embedding_service import embed_texts
from app.services.model_loader import get_model_manager


@dataclass
class DuplicateMatch:
    existing_doc_id: str
    existing_filename: str
    dup_type: str  # exact | semantic | partial
    similarity_score: float
    matched_chunks: int
    total_candidate_chunks: int


@dataclass
class DuplicateReport:
    status: str  # none | exact | semantic | partial
    matches: list[DuplicateMatch] = field(default_factory=list)
    calibrated_tau_used: float = 0.736


def _get_calibrated_tau() -> float:
    try:
        manifest = get_model_manager().get_manifest()
        return float(manifest["selected_models"]["CDH_embeddings"]["task_c_tau"])
    except Exception:
        return 0.736


def check_exact_duplicate(db: Session, user_id: str, sha256_hash: str, exclude_doc_id: Optional[str] = None) -> Optional[Document]:
    """Check if the same user already owns a document with an identical SHA-256 hash."""
    q = db.query(Document).filter(
        Document.user_id == user_id,
        Document.sha256_hash == sha256_hash,
        Document.status != "failed",
    )
    if exclude_doc_id:
        q = q.filter(Document.id != exclude_doc_id)
    return q.first()


def detect_semantic_duplicates(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    candidate_doc_id: str,
    candidate_chunks: list[str],
    candidate_embeddings: list[list[float]] | None = None,
    persist_groups: bool = True,
) -> DuplicateReport:
    """Detect semantic or partial redundancy against existing user documents in ChromaDB."""
    tau = _get_calibrated_tau()
    if not candidate_chunks:
        return DuplicateReport(status="none", calibrated_tau_used=tau)

    embs = candidate_embeddings or embed_texts(candidate_chunks)

    # Track per-existing-doc best similarity for each candidate chunk
    doc_best_sims: dict[str, list[float]] = defaultdict(list)
    doc_matched_counts: dict[str, int] = defaultdict(int)

    for emb in embs:
        res = vector_store.query_user_chunks(user_id=user_id, query_embedding=emb, n_results=8)
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        metas = res.get("metadatas", [[]])[0]

        best_per_doc_this_chunk: dict[str, float] = {}
        for _cid, dist, meta in zip(ids, dists, metas):
            other_doc_id = meta.get("doc_id")
            if not other_doc_id or other_doc_id == candidate_doc_id:
                continue
            cos_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            if cos_sim > best_per_doc_this_chunk.get(other_doc_id, 0.0):
                best_per_doc_this_chunk[other_doc_id] = cos_sim

        for odoc, sim in best_per_doc_this_chunk.items():
            doc_best_sims[odoc].append(sim)
            if sim >= tau:
                doc_matched_counts[odoc] += 1

    matches: list[DuplicateMatch] = []
    n_cand = len(candidate_chunks)
    for other_doc_id, sims in doc_best_sims.items():
        mean_sim = sum(sims) / n_cand
        matched = doc_matched_counts[other_doc_id]
        overlap_ratio = matched / n_cand

        if mean_sim >= 0.85 or (overlap_ratio >= 0.75 and mean_sim >= tau):
            dup_type = "semantic"
        elif overlap_ratio >= 0.35 or (matched >= 2 and mean_sim >= 0.65):
            dup_type = "partial"
        else:
            continue

        other_doc = db.get(Document, other_doc_id)
        fname = other_doc.original_filename if other_doc else other_doc_id
        matches.append(
            DuplicateMatch(
                existing_doc_id=other_doc_id,
                existing_filename=fname,
                dup_type=dup_type,
                similarity_score=round(mean_sim, 4),
                matched_chunks=matched,
                total_candidate_chunks=n_cand,
            )
        )

        if persist_groups:
            db.add(
                DuplicateGroup(
                    user_id=user_id,
                    primary_doc_id=other_doc_id,
                    duplicate_doc_id=candidate_doc_id,
                    dup_type=dup_type,
                    similarity_score=round(mean_sim, 4),
                    resolution="pending",
                )
            )

    if persist_groups and matches:
        db.commit()

    matches.sort(key=lambda m: m.similarity_score, reverse=True)
    overall = "none"
    if any(m.dup_type == "semantic" for m in matches):
        overall = "semantic"
    elif any(m.dup_type == "partial" for m in matches):
        overall = "partial"

    return DuplicateReport(status=overall, matches=matches, calibrated_tau_used=tau)
