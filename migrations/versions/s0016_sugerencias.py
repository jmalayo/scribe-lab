"""sugerencias

Revision ID: s0016_sugerencias
Revises: s0015_rutas
Create Date: 2026-11-06
"""
import sqlalchemy as sa
from alembic import op

revision = "s0016_sugerencias"
down_revision = "s0015_rutas"
branch_labels = None
depends_on = None


def upgrade() -> None:

    op.add_column("consultas", sa.Column("sugerencia", sa.Text))
    op.add_column("consultas", sa.Column("sugerencia_aceptada_en", sa.DateTime(timezone=True)))
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_historial') THEN
                GRANT UPDATE (sugerencia_aceptada_en) ON consultas TO app_historial;
            END IF;
        END
        $$
        """
    )


def downgrade() -> None:

    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_historial') THEN
                REVOKE UPDATE (sugerencia_aceptada_en) ON consultas FROM app_historial;
            END IF;
        END
        $$
        """
    )

    op.drop_column("consultas", "sugerencia_aceptada_en")
    op.drop_column("consultas", "sugerencia")
