"""rutas

Revision ID: s0015_rutas
Revises: s0014_reemplazos
Create Date: 2026-11-05
"""
import sqlalchemy as sa
from alembic import op

revision = "s0015_rutas"
down_revision = "s0014_reemplazos"
branch_labels = None
depends_on = None

COLUMNS = (
    ("ruta", sa.Text),
    ("ruta_predicha", sa.Text),
    ("ruta_confianza", sa.Float),
    ("ruta_origen", sa.Text),
)


def upgrade() -> None:

    for name, kind in COLUMNS:
        op.add_column("consultas", sa.Column(name, kind))


def downgrade() -> None:

    for name, _ in reversed(COLUMNS):
        op.drop_column("consultas", name)
