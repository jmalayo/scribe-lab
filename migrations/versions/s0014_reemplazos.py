"""reemplazos

Revision ID: s0014_reemplazos
Revises: s0013_historial
Create Date: 2026-11-05
"""
import sqlalchemy as sa
from alembic import op

revision = "s0014_reemplazos"
down_revision = "s0013_historial"
branch_labels = None
depends_on = None


def upgrade() -> None:

    op.add_column("consultas", sa.Column("reemplaza_id", sa.Uuid))


def downgrade() -> None:

    op.drop_column("consultas", "reemplaza_id")
