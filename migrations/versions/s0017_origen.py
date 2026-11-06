"""origen

Revision ID: s0017_origen
Revises: s0016_sugerencias
Create Date: 2026-11-06
"""
import sqlalchemy as sa
from alembic import op

revision = "s0017_origen"
down_revision = "s0016_sugerencias"
branch_labels = None
depends_on = None


def upgrade() -> None:

    op.add_column("consultas", sa.Column("origen", sa.Text))


def downgrade() -> None:

    op.drop_column("consultas", "origen")
