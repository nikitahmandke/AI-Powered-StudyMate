"""ChromaDB persistent client and strict tenant-isolated vector contract."""

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import get_settings


COLLECTION_NAME = "studymate_chunks_v1"

REQUIRED_METADATA_KEYS = {
    "user_id",
    "doc_id",
    "subject_id",
    "material_type",
    "doc_format",
    "source_filename",
    "ref_label",
    "chunk_idx",
    "content_hash",
}


class StudyMateVectorStore:
    """Local persistent ChromaDB wrapper enforcing per-user metadata isolation."""

    def __init__(self, persist_dir: Path | None = None) -> None:
        settings = get_settings()
        target_dir = persist_dir or settings.chroma_persist_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(target_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Upsert document chunks after validating mandatory tenant & citation metadata."""
        for meta in metadatas:
            missing = REQUIRED_METADATA_KEYS - set(meta.keys())
            if missing:
                raise ValueError(f"Missing required ChromaDB metadata keys: {sorted(missing)}")
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def query_user_chunks(
        self,
        user_id: str,
        query_embedding: list[float],
        n_results: int = 5,
        subject_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Retrieve chunks strictly filtered by user_id, optional subject_id, and optional document_ids."""
        if not user_id:
            raise ValueError("user_id is required for tenant-isolated vector retrieval")
        clauses: list[dict[str, Any]] = [{"user_id": user_id}]
        clean_docs = [str(d).strip() for d in (document_ids or []) if str(d).strip()]
        if clean_docs:
            if len(clean_docs) == 1:
                clauses.append({"doc_id": clean_docs[0]})
            else:
                clauses.append({"doc_id": {"$in": clean_docs}})
        elif subject_id:
            clauses.append({"subject_id": subject_id})

        where_filter: dict[str, Any] = clauses[0] if len(clauses) == 1 else {"$and": clauses}
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
        )

    def delete_user_document(self, user_id: str, doc_id: str) -> None:
        """Delete all vectors belonging to a specific user's document."""
        self.collection.delete(where={"$and": [{"user_id": user_id}, {"doc_id": doc_id}]})

    def update_document_metadata(
        self,
        user_id: str,
        doc_id: str,
        *,
        subject_id: str | None = None,
        update_subject: bool = False,
        source_filename: str | None = None,
    ) -> int:
        """Update ChromaDB chunk metadata in-place when a material is renamed or reassigned."""
        raw = self.collection.get(
            where={"$and": [{"user_id": user_id}, {"doc_id": doc_id}]},
            include=["metadatas"],
        )
        ids = raw.get("ids", []) or []
        metas = raw.get("metadatas", []) or []
        if not ids:
            return 0
        updated_metas: list[dict[str, Any]] = []
        for m in metas:
            nm = dict(m or {})
            if update_subject:
                nm["subject_id"] = subject_id or ""
            if source_filename is not None:
                nm["source_filename"] = source_filename
            updated_metas.append(nm)
        self.collection.update(ids=ids, metadatas=updated_metas)
        return len(ids)
