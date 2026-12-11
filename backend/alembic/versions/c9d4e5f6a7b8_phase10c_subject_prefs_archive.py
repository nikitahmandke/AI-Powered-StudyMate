"""phase10c subject preferences and archive status

Revision ID: c9d4e5f6a7b8
Revises: b7e2d4a9c1f0
Create Date: 2026-12-11 13:10:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "c9d4e5f6a7b8"
down_revision = "b7e2d4a9c1f0"
branch_labels = None
depends_on = None


def _cols(table_name: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(table_name):
        return set()
    return {c["name"] for c in inspector.get_columns(table_name)}


def upgrade() -> None:
    subj_cols = _cols("subjects")
    if subj_cols:
        with op.batch_alter_table("subjects") as batch_op:
            if "daily_hours_pref" not in subj_cols:
                batch_op.add_column(sa.Column("daily_hours_pref", sa.Float(), nullable=True))
            if "notes" not in subj_cols:
                batch_op.add_column(sa.Column("notes", sa.Text(), nullable=True))
            if "is_archived" not in subj_cols:
                batch_op.add_column(sa.Column("is_archived", sa.Boolean(), nullable=False, server_default=sa.text("0")))


def downgrade() -> None:
    subj_cols = _cols("subjects")
    if subj_cols:
        with op.batch_alter_table("subjects") as batch_op:
            for col in ("is_archived", "notes", "daily_hours_pref"):
                if col in subj_cols:
                    batch_op.drop_column(col)
