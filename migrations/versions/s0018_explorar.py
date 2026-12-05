"""explorar

Revision ID: s0018_explorar
Revises: s0017_origen
Create Date: 2026-11-08
"""
import sqlalchemy as sa
from alembic import op

revision = "s0018_explorar"
down_revision = "s0017_origen"
branch_labels = None
depends_on = None

TABLES = (
    "carpetas",
    "carpeta_documentos",
    "documentos_cliente",
    "resumenes_cliente",
    "vocabulario_cliente",
    "preguntas_clave",
    "pregunta_clave_chunks",
    "pregunta_clave_variantes",
    "preguntas_clave_usadas",
)


def _id() -> sa.Column:

    return sa.Column("id", sa.Uuid, primary_key=True, server_default=sa.text("gen_random_uuid()"))


def _owner() -> list[sa.Column]:

    return [sa.Column("cliente_id", sa.Uuid, nullable=False), sa.Column("api_key_id", sa.Uuid)]


def _created() -> sa.Column:

    return sa.Column("creada_en", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


def _updated() -> sa.Column:

    return sa.Column("actualizada_en", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


def upgrade() -> None:

    op.create_table(
        "carpetas",
        _id(),
        *_owner(),
        sa.Column("nombre", sa.Text, nullable=False),
        _created(),
        _updated(),
        sa.CheckConstraint("length(nombre) BETWEEN 1 AND 80", name="carpetas_nombre"),
    )
    op.create_index("carpetas_dueno", "carpetas", ["cliente_id", "api_key_id"])
    op.create_table(
        "carpeta_documentos",
        sa.Column("carpeta_id", sa.Uuid, sa.ForeignKey("carpetas.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("doc_id", sa.Text, primary_key=True),
        sa.Column("agregado_en", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "documentos_cliente",
        _id(),
        *_owner(),
        sa.Column("doc_id", sa.Text, nullable=False, unique=True),
        sa.Column("nombre", sa.Text, nullable=False),
        sa.Column("markdown", sa.Text, nullable=False),
        sa.Column("palabras", sa.Integer, nullable=False),
        sa.Column("sha256", sa.Text, nullable=False),
        _created(),
        sa.CheckConstraint("nombre ~ '^[A-Za-z0-9._-]+\\.md$'", name="documentos_cliente_nombre"),
        sa.UniqueConstraint("cliente_id", "api_key_id", "nombre", name="documentos_cliente_dueno_nombre", postgresql_nulls_not_distinct=True),
    )
    op.create_table(
        "resumenes_cliente",
        _id(),
        *_owner(),
        sa.Column("doc_id", sa.Text, nullable=False),
        sa.Column("titulo", sa.Text, nullable=False),
        sa.Column("markdown", sa.Text, nullable=False),
        _created(),
        _updated(),
        sa.CheckConstraint("length(titulo) BETWEEN 1 AND 80", name="resumenes_cliente_titulo"),
    )
    op.create_index("resumenes_cliente_documento", "resumenes_cliente", ["cliente_id", "doc_id"])
    op.create_table(
        "vocabulario_cliente",
        _id(),
        *_owner(),
        sa.Column("termino", sa.Text, nullable=False),
        sa.Column("clave", sa.Text, nullable=False),
        sa.Column("concepto", sa.Text),
        sa.Column("accion", sa.Text, nullable=False),
        _created(),
        _updated(),
        sa.CheckConstraint("accion IN ('agregado', 'oculto')", name="vocabulario_cliente_accion"),
        sa.CheckConstraint("length(termino) BETWEEN 1 AND 80", name="vocabulario_cliente_termino"),
        sa.UniqueConstraint("cliente_id", "api_key_id", "clave", name="vocabulario_cliente_dueno_clave", postgresql_nulls_not_distinct=True),
    )
    op.create_table(
        "preguntas_clave",
        _id(),
        sa.Column("semilla_chunk_id", sa.Text, nullable=False, unique=True),
        sa.Column("doc_id", sa.Text, nullable=False),
        sa.Column("estado", sa.Text, nullable=False),
        sa.Column("puntaje", sa.Float, nullable=False, server_default="0"),
        sa.Column("recuperaciones", sa.Integer, nullable=False, server_default="0"),
        sa.Column("posicion", sa.Integer),
        _created(),
        _updated(),
        sa.CheckConstraint("estado IN ('activa', 'archivada', 'obsoleta', 'fallida')", name="preguntas_clave_estado"),
    )
    op.create_table(
        "pregunta_clave_chunks",
        sa.Column("pregunta_id", sa.Uuid, sa.ForeignKey("preguntas_clave.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("chunk_id", sa.Text, primary_key=True),
        sa.Column("doc_id", sa.Text, nullable=False),
        sa.Column("orden", sa.Integer, nullable=False),
    )
    op.create_table(
        "pregunta_clave_variantes",
        sa.Column("pregunta_id", sa.Uuid, sa.ForeignKey("preguntas_clave.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("numero", sa.Integer, primary_key=True),
        sa.Column("texto", sa.Text, nullable=False),
        _created(),
        sa.CheckConstraint("numero BETWEEN 1 AND 5", name="pregunta_clave_variantes_numero"),
    )
    op.create_table(
        "preguntas_clave_usadas",
        _id(),
        *_owner(),
        sa.Column("pregunta_id", sa.Uuid, sa.ForeignKey("preguntas_clave.id", ondelete="CASCADE"), nullable=False),
        sa.Column("numero", sa.Integer, nullable=False),
        sa.Column("consulta_id", sa.Uuid),
        sa.Column("usada_en", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("preguntas_clave_usadas_dueno", "preguntas_clave_usadas", ["cliente_id", "api_key_id"])
    op.execute(
        f"""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_explorar') THEN
                CREATE ROLE app_explorar NOLOGIN;
            END IF;

            GRANT SELECT ON consultas, consulta_chunks TO app_explorar;
            GRANT SELECT, INSERT, UPDATE, DELETE ON {", ".join(TABLES)} TO app_explorar;
        END
        $$
        """
    )


def downgrade() -> None:

    op.execute(
        f"""
        DO $$
        BEGIN
            REVOKE ALL ON consultas, consulta_chunks, {", ".join(TABLES)} FROM app_explorar;
            DROP ROLE app_explorar;
        EXCEPTION
            WHEN dependent_objects_still_exist THEN NULL;
        END
        $$
        """
    )

    for name in reversed(TABLES):
        op.drop_table(name)
