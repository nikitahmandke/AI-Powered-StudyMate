"""phase10b multimodal sources and timestamp metadata

Revision ID: b7e2d4a9c1f0
Revises: a4c8e9f1b2d3
Create Date: 2026-12-11 08:25:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "b7e2d4a9c1f0"
down_revision = "a4c8e9f1b2d3"
branch_labels = None
depends_on = None


def _cols(table_name: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(table_name):
        return set()
    return {c["name"] for c in inspector.get_columns(table_name)}


def _indexes(table_name: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(table_name):
        return set()
    return {idx["name"] for idx in inspector.get_indexes(table_name) if idx.get("name")}


def upgrade() -> None:
    doc_cols = _cols("documents")
    if doc_cols:
        with op.batch_alter_table("documents") as batch_op:
            if "source_url" not in doc_cols:
                batch_op.add_column(sa.Column("source_url", sa.String(length=600), nullable=True))
            if "external_id" not in doc_cols:
                batch_op.add_column(sa.Column("external_id", sa.String(length=128), nullable=True))
            if "media_duration_sec" not in doc_cols:
                batch_op.add_column(sa.Column("media_duration_sec", sa.Float(), nullable=True))
            if "transcript_language" not in doc_cols:
                batch_op.add_column(sa.Column("transcript_language", sa.String(length=32), nullable=True))
            if "transcript_source" not in doc_cols:
                batch_op.add_column(sa.Column("transcript_source", sa.String(length=48), nullable=True))
            if "media_meta_json" not in doc_cols:
                batch_op.add_column(sa.Column("media_meta_json", sa.Text(), nullable=True))
        if "ix_documents_external_id" not in _indexes("documents"):
            op.create_index("ix_documents_external_id", "documents", ["external_id"], unique=False)

    chunk_cols = _cols("document_chunks")
    if chunk_cols:
        with op.batch_alter_table("document_chunks") as batch_op:
            if "start_sec" not in chunk_cols:
                batch_op.add_column(sa.Column("start_sec", sa.Float(), nullable=True))
            if "end_sec" not in chunk_cols:
                batch_op.add_column(sa.Column("end_sec", sa.Float(), nullable=True))
            if "source_modality" not in chunk_cols:
                batch_op.add_column(sa.Column("source_modality", sa.String(length=32), nullable=False, server_default="text"))
            if "ocr_confidence" not in chunk_cols:
                batch_op.add_column(sa.Column("ocr_confidence", sa.Float(), nullable=True))


def downgrade() -> None:
    chunk_cols = _cols("document_chunks")
    if chunk_cols:
        with op.batch_alter_table("document_chunks") as batch_op:
            for col in ("ocr_confidence", "source_modality", "end_sec", "start_sec"):
                if col in chunk_cols:
                    batch_op.drop_column(col)

    doc_cols = _cols("documents")
    if doc_cols:
        if "ix_documents_external_id" in _indexes("documents"):
            op.drop_index("ix_documents_external_id", table_name="documents")
        with op.batch_alter_table("documents") as batch_op:
            for col in (
                "media_meta_json",
                "transcript_source",
                "transcript_language",
                "media_duration_sec",
                "external_id",
                "source_url",
            ):
                if col in doc_cols:
                    batch_op.drop_column(col)
