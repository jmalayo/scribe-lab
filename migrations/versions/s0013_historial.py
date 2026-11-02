"""historial

Revision ID: s0013_historial
Revises: s0012_canario_ejecuciones
Create Date: 2026-11-05
"""
import sqlalchemy as sa
from alembic import op

revision = "s0013_historial"
down_revision = "s0012_canario_ejecuciones"
branch_labels = None
depends_on = None


def upgrade() -> None:

    op.add_column("sesiones", sa.Column("cliente_id", sa.Uuid))
    op.add_column("sesiones", sa.Column("titulo", sa.Text))
    op.add_column("sesiones", sa.Column("borrada_en", sa.DateTime(timezone=True)))
    op.add_column("consulta_chunks", sa.Column("texto", sa.Text))
    op.add_column("consulta_chunks", sa.Column("tablas", sa.Text))
    op.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_historial') THEN
                CREATE ROLE app_historial NOLOGIN;
            END IF;

            GRANT SELECT ON sesiones, consultas, consulta_chunks TO app_historial;
            GRANT UPDATE (titulo, borrada_en) ON sesiones TO app_historial;
        END
        $$
        """
    )


def downgrade() -> None:

    op.execute(
        """
        DO $$
        BEGIN
            REVOKE ALL ON sesiones, consultas, consulta_chunks FROM app_historial;
            DROP ROLE app_historial;
        EXCEPTION
            WHEN dependent_objects_still_exist THEN NULL;
        END
        $$
        """
    )
    op.drop_column("consulta_chunks", "tablas")
    op.drop_column("consulta_chunks", "texto")
    op.drop_column("sesiones", "borrada_en")
    op.drop_column("sesiones", "titulo")
    op.drop_column("sesiones", "cliente_id")
