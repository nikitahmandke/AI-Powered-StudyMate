"""phase10a_hierarchy_cache_and_revision

Revision ID: a4c8e9f1b2d3
Revises: 2b9b706031de
Create Date: 2026-12-11 08:05:00.000000
"""
from __future__ import annotations

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = "a4c8e9f1b2d3"
down_revision: Union[str, None] = "2b9b706031de"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _col_names(insp: sa.Inspector, table: str) -> set[str]:
    if table not in insp.get_table_names():
        return set()
    return {c["name"] for c in insp.get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = set(insp.get_table_names())

    # 1. Syllabi cache & raw_text columns (idempotent for existing populated DBs)
    syl_cols = _col_names(insp, "syllabi")
    if syl_cols:
        with op.batch_alter_table("syllabi", schema=None) as batch_op:
            if "raw_text" not in syl_cols:
                batch_op.add_column(sa.Column("raw_text", sa.Text(), nullable=True))
            if "coverage_dirty" not in syl_cols:
                batch_op.add_column(
                    sa.Column("coverage_dirty", sa.Boolean(), nullable=False, server_default=sa.text("1"))
                )
            if "coverage_cached_at" not in syl_cols:
                batch_op.add_column(sa.Column("coverage_cached_at", sa.DateTime(timezone=True), nullable=True))

    # 2. Hierarchical syllabus_topics columns (idempotent)
    topic_cols = _col_names(insp, "syllabus_topics")
    if topic_cols:
        with op.batch_alter_table("syllabus_topics", schema=None) as batch_op:
            if "parent_topic_id" not in topic_cols:
                batch_op.add_column(sa.Column("parent_topic_id", sa.String(length=36), nullable=True))
            if "node_level" not in topic_cols:
                batch_op.add_column(
                    sa.Column("node_level", sa.String(length=16), nullable=False, server_default=sa.text("'topic'"))
                )
            if "order_index" not in topic_cols:
                batch_op.add_column(
                    sa.Column("order_index", sa.Integer(), nullable=False, server_default=sa.text("0"))
                )
            if "mapping_evidence_json" not in topic_cols:
                batch_op.add_column(sa.Column("mapping_evidence_json", sa.Text(), nullable=True))
            if "study_hours_est" not in topic_cols:
                batch_op.add_column(
                    sa.Column("study_hours_est", sa.Float(), nullable=False, server_default=sa.text("1.0"))
                )

    # 3. Batch 6 Smart Revision tables (idempotent)
    if "revision_artifacts" not in tables:
        op.create_table(
            "revision_artifacts",
            sa.Column("id", sa.String(length=36), nullable=False),
            sa.Column("user_id", sa.String(length=36), nullable=False),
            sa.Column("subject_id", sa.String(length=36), nullable=True),
            sa.Column("topic_id", sa.String(length=36), nullable=True),
            sa.Column("mode", sa.String(length=32), nullable=False),
            sa.Column("concept_title", sa.String(length=255), nullable=False),
            sa.Column("content_json", sa.Text(), nullable=False),
            sa.Column("citations_json", sa.Text(), nullable=True),
            sa.Column("insufficient_evidence", sa.Boolean(), nullable=False, server_default=sa.text("0")),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["subject_id"], ["subjects.id"], ondelete="SET NULL"),
            sa.ForeignKeyConstraint(["topic_id"], ["syllabus_topics.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        with op.batch_alter_table("revision_artifacts", schema=None) as batch_op:
            batch_op.create_index(batch_op.f("ix_revision_artifacts_mode"), ["mode"], unique=False)
            batch_op.create_index(batch_op.f("ix_revision_artifacts_topic_id"), ["topic_id"], unique=False)
            batch_op.create_index(batch_op.f("ix_revision_artifacts_user_id"), ["user_id"], unique=False)

    if "flashcard_reviews" not in tables:
        op.create_table(
            "flashcard_reviews",
            sa.Column("id", sa.String(length=36), nullable=False),
            sa.Column("user_id", sa.String(length=36), nullable=False),
            sa.Column("artifact_id", sa.String(length=36), nullable=True),
            sa.Column("topic_id", sa.String(length=36), nullable=True),
            sa.Column("card_key", sa.String(length=64), nullable=False),
            sa.Column("front", sa.Text(), nullable=False),
            sa.Column("back", sa.Text(), nullable=False),
            sa.Column("confidence_label", sa.String(length=24), nullable=False),
            sa.Column("quality_rating", sa.Integer(), nullable=False),
            sa.Column("ease_factor", sa.Float(), nullable=False),
            sa.Column("interval_days", sa.Integer(), nullable=False),
            sa.Column("repetitions", sa.Integer(), nullable=False),
            sa.Column("next_review_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["artifact_id"], ["revision_artifacts.id"], ondelete="SET NULL"),
            sa.ForeignKeyConstraint(["topic_id"], ["syllabus_topics.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        with op.batch_alter_table("flashcard_reviews", schema=None) as batch_op:
            batch_op.create_index(batch_op.f("ix_flashcard_reviews_card_key"), ["card_key"], unique=False)
            batch_op.create_index(batch_op.f("ix_flashcard_reviews_topic_id"), ["topic_id"], unique=False)
            batch_op.create_index(batch_op.f("ix_flashcard_reviews_user_id"), ["user_id"], unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = set(insp.get_table_names())

    if "flashcard_reviews" in tables:
        op.drop_table("flashcard_reviews")
    if "revision_artifacts" in tables:
        op.drop_table("revision_artifacts")

    topic_cols = _col_names(insp, "syllabus_topics")
    if topic_cols:
        with op.batch_alter_table("syllabus_topics", schema=None) as batch_op:
            for col in ("study_hours_est", "mapping_evidence_json", "order_index", "node_level", "parent_topic_id"):
                if col in topic_cols:
                    batch_op.drop_column(col)

    syl_cols = _col_names(insp, "syllabi")
    if syl_cols:
        with op.batch_alter_table("syllabi", schema=None) as batch_op:
            for col in ("coverage_cached_at", "coverage_dirty", "raw_text"):
                if col in syl_cols:
                    batch_op.drop_column(col)
