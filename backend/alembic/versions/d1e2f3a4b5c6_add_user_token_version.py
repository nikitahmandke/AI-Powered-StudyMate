"""add user token_version for password-change session revocation

Revision ID: d1e2f3a4b5c6
Revises: c9d4e5f6a7b8
Create Date: 2026-12-12 01:20:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "d1e2f3a4b5c6"
down_revision = "c9d4e5f6a7b8"
branch_labels = None
depends_on = None


def _cols(table_name: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(table_name):
        return set()
    return {c["name"] for c in inspector.get_columns(table_name)}


def upgrade() -> None:
    user_cols = _cols("users")
    if user_cols and "token_version" not in user_cols:
        with op.batch_alter_table("users") as batch_op:
            batch_op.add_column(
                sa.Column("token_version", sa.Integer(), nullable=False, server_default=sa.text("0"))
            )


def downgrade() -> None:
    user_cols = _cols("users")
    if user_cols and "token_version" in user_cols:
        with op.batch_alter_table("users") as batch_op:
            batch_op.drop_column("token_version")
