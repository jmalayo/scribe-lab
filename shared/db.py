import json
import uuid
from datetime import datetime, timedelta

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Connection,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    Table,
    Text,
    UniqueConstraint,
    Uuid,
    create_engine,
    event,
    exists,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, insert

from shared.settings import settings

BATCH_SIZE = 3000

metadata = MetaData()

documentos = Table(
    "documentos",
    metadata,
    Column(
        "id",
        Uuid,
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    ),
    Column("coleccion", Text, nullable=False),
    Column("nombre", Text, nullable=False),
    Column(
        "sha256",
        Text,
        nullable=False,
        unique=True,
    ),
    Column(
        "ingestado_en",
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    ),
    CheckConstraint("coleccion IN ('propia', 'cliente')", name="documentos_coleccion"),
)

chunks = Table(
    "chunks",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column(
        "documento_id",
        Uuid,
        ForeignKey("documentos.id", ondelete="RESTRICT"),
        nullable=False,
    ),
    Column("idx", Integer, nullable=False),
    Column("texto", Text, nullable=False),
    Column("n_tokens", Integer, nullable=False),
    CheckConstraint("n_tokens > 0", name="chunks_n_tokens"),
    UniqueConstraint("documento_id", "idx", name="chunks_documento_idx"),
)

preguntas = Table(
    "preguntas",
    metadata,
    Column("id", Text, primary_key=True),
    Column("biblioteca", Text, nullable=False),
    Column("tipo", Text, nullable=False),
    Column("pregunta", Text, nullable=False),
    Column("respuesta_esperada", Text, nullable=False),
    Column("gold_hash", Text, nullable=False),
    CheckConstraint(
        "tipo IN ('simple', 'comparativa_mismo_doc', 'comparativa_entre_docs', 'sin_respuesta')",
        name="preguntas_tipo",
    ),
)

pregunta_documentos = Table(
    "pregunta_documentos",
    metadata,
    Column(
        "pregunta_id",
        Text,
        ForeignKey("preguntas.id", ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column(
        "documento_id",
        Uuid,
        ForeignKey("documentos.id", ondelete="RESTRICT"),
        primary_key=True,
    ),
)


corridas_eval = Table(
    "corridas_eval",
    metadata,
    Column(
        "id",
        Uuid,
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    ),
    Column("experimento", Text, nullable=False),
    Column("metodo", Text, nullable=False),
    Column("config", JSONB, nullable=False),
    Column("git_commit", Text, nullable=False),
    Column(
        "mlflow_run_id",
        Text,
        nullable=False,
        unique=True,
    ),
    Column("creada_en", DateTime(timezone=True), nullable=False),
)

resultados_pregunta = Table(
    "resultados_pregunta",
    metadata,
    Column(
        "corrida_id",
        Uuid,
        ForeignKey("corridas_eval.id", ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column(
        "pregunta_id",
        Text,
        ForeignKey("preguntas.id", ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("gold_hash", Text, nullable=False),
    Column("respuesta", Text, nullable=False),
    Column("latencia_ms", Float, nullable=False),
    Column("tokens", Integer, nullable=False),
    Column("gold_spans_at_10", Integer),
    CheckConstraint("gold_spans_at_10 >= 0", name="resultados_pregunta_gold_spans_at_10"),
)

veredictos = Table(
    "veredictos",
    metadata,
    Column("corrida_id", Uuid, primary_key=True),
    Column("pregunta_id", Text, primary_key=True),
    Column("fuente", Text, primary_key=True),
    Column("veredicto", Text, nullable=False),
    Column("motivo", Text, nullable=False),
    ForeignKeyConstraint(
        ["corrida_id", "pregunta_id"],
        ["resultados_pregunta.corrida_id", "resultados_pregunta.pregunta_id"],
        ondelete="RESTRICT",
    ),
    CheckConstraint("fuente IN ('juez', 'humano')", name="veredictos_fuente"),
    CheckConstraint(
        "veredicto IN ('correcta', 'parcial', 'incorrecta', 'abstencion')",
        name="veredictos_veredicto",
    ),
)


conversaciones_eval = Table(
    "conversaciones_eval",
    metadata,
    Column("conjunto", Text, primary_key=True),
    Column("conv_id", Text, primary_key=True),
    Column("tipo", Text, nullable=False),
    Column("split", Text, nullable=False),
    Column("autor", Text),
    Column("ref_id", Text),
    Column("pregunta_autonoma", Text, nullable=False),
    Column("respuesta_esperada", Text),
    Column("gold_spans", JSONB, nullable=False),
    Column("source_doc", Text),
    Column("usa_historial", Boolean, nullable=False),
    Column("debe_abstenerse", Boolean, nullable=False),
    CheckConstraint("split IN ('dev', 'test')", name="conversaciones_eval_split"),
)

turnos_eval = Table(
    "turnos_eval",
    metadata,
    Column("conjunto", Text, primary_key=True),
    Column("conv_id", Text, primary_key=True),
    Column("idx", Integer, primary_key=True),
    Column("rol", Text, nullable=False),
    Column("texto", Text, nullable=False),
    Column("ref_id", Text),
    ForeignKeyConstraint(
        ["conjunto", "conv_id"],
        ["conversaciones_eval.conjunto", "conversaciones_eval.conv_id"],
        ondelete="RESTRICT",
    ),
    CheckConstraint("rol IN ('user', 'assistant')", name="turnos_eval_rol"),
)

sesiones = Table(
    "sesiones",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("api_key_id", Uuid),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("cliente_id", Uuid),
    Column("titulo", Text),
    Column("borrada_en", DateTime(timezone=True)),
)

consultas = Table(
    "consultas",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("request_id", Text, nullable=False),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("api_key_id", Uuid),
    Column("sesion_id", Uuid),
    Column("turno", Integer),
    Column("pregunta", Text, nullable=False),
    Column("pregunta_reescrita", Text),
    Column("respuesta", Text),
    Column("estado", Integer, nullable=False),
    Column("error", Text),
    Column("abstencion", Boolean),
    Column("grounding_score", Float),
    Column("oraciones_sin_respaldo", Integer),
    Column("latencia_total_ms", Float),
    Column("latencia_embedding_ms", Float),
    Column("latencia_busqueda_ms", Float),
    Column("latencia_rerank_ms", Float),
    Column("latencia_llm_ms", Float),
    Column("latencia_grounding_ms", Float),
    Column("tokens_entrada", Integer),
    Column("tokens_salida", Integer),
    Column("proveedor", Text),
    Column("modelo", Text),
    Column("pipeline_version", Text, nullable=False),
    Column("prompt_version", Text, nullable=False),
    Column("reemplaza_id", Uuid),
    Column("ruta", Text),
    Column("ruta_predicha", Text),
    Column("ruta_confianza", Float),
    Column("ruta_origen", Text),
    Column("sugerencia", Text),
    Column("sugerencia_aceptada_en", DateTime(timezone=True)),
    Column("origen", Text),
    CheckConstraint("turno >= 1", name="consultas_turno"),
)

consulta_chunks = Table(
    "consulta_chunks",
    metadata,
    Column("consulta_id", Uuid, primary_key=True),
    Column("posicion", Integer, primary_key=True),
    Column("chunk_id", Text, nullable=False),
    Column("doc_id", Text, nullable=False),
    Column("score", Float),
    Column("texto", Text),
    Column("tablas", Text),
    CheckConstraint("posicion >= 1", name="consulta_chunks_posicion"),
)

feedback = Table(
    "feedback",
    metadata,
    Column(
        "id",
        Uuid,
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    ),
    Column("consulta_id", Uuid, nullable=False),
    Column("valor", SmallInteger, nullable=False),
    Column("comentario", Text),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("valor IN (-1, 1)", name="feedback_valor"),
)


api_keys = Table(
    "api_keys",
    metadata,
    Column(
        "id",
        Uuid,
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    ),
    Column(
        "dueno",
        Text,
        nullable=False,
        unique=True,
    ),
    Column(
        "hash",
        Text,
        nullable=False,
        unique=True,
    ),
    Column("limite_por_minuto", Integer, nullable=False, server_default="60"),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("revocada_en", DateTime(timezone=True)),
    CheckConstraint("limite_por_minuto > 0", name="api_keys_limite_por_minuto"),
)


canario_ejecuciones = Table(
    "canario_ejecuciones",
    metadata,
    Column(
        "id",
        Uuid,
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    ),
    Column("corrida_id", Text, nullable=False),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("pregunta", Text, nullable=False),
    Column("estado", Text, nullable=False),
    Column("codigo_http", Integer),
    Column("latencia_ms", Float),
    Column("motivo", Text),
    CheckConstraint("estado IN ('ok', 'falla')", name="canario_ejecuciones_estado"),
)


def _owner_columns() -> list[Column]:

    return [Column("cliente_id", Uuid, nullable=False), Column("api_key_id", Uuid)]


carpetas = Table(
    "carpetas",
    metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    *_owner_columns(),
    Column("nombre", Text, nullable=False),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("actualizada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),

    CheckConstraint("length(nombre) BETWEEN 1 AND 80", name="carpetas_nombre"),
    Index("carpetas_dueno", "cliente_id", "api_key_id"),
)

carpeta_documentos = Table(
    "carpeta_documentos",
    metadata,
    Column("carpeta_id", Uuid, ForeignKey("carpetas.id", ondelete="CASCADE"), primary_key=True),
    Column("doc_id", Text, primary_key=True),
    Column("agregado_en", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

documentos_cliente = Table(
    "documentos_cliente",
    metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    *_owner_columns(),
    Column("doc_id", Text, nullable=False, unique=True),
    Column("nombre", Text, nullable=False),
    Column("markdown", Text, nullable=False),
    Column("palabras", Integer, nullable=False),
    Column("sha256", Text, nullable=False),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),

    CheckConstraint("nombre ~ '^[A-Za-z0-9._-]+\\.md$'", name="documentos_cliente_nombre"),
    UniqueConstraint("cliente_id", "api_key_id", "nombre", name="documentos_cliente_dueno_nombre", postgresql_nulls_not_distinct=True),

)

resumenes_cliente = Table(
    "resumenes_cliente",
    metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    *_owner_columns(),
    Column("doc_id", Text, nullable=False),
    Column("titulo", Text, nullable=False),
    Column("markdown", Text, nullable=False),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("actualizada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),

    CheckConstraint("length(titulo) BETWEEN 1 AND 80", name="resumenes_cliente_titulo"),
    Index("resumenes_cliente_documento", "cliente_id", "doc_id"),
)

vocabulario_cliente = Table(
    "vocabulario_cliente",
    metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    *_owner_columns(),
    Column("termino", Text, nullable=False),
    Column("clave", Text, nullable=False),
    Column("concepto", Text),
    Column("accion", Text, nullable=False),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("actualizada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),

    CheckConstraint("accion IN ('agregado', 'oculto')", name="vocabulario_cliente_accion"),
    CheckConstraint("length(termino) BETWEEN 1 AND 80", name="vocabulario_cliente_termino"),
    UniqueConstraint("cliente_id", "api_key_id", "clave", name="vocabulario_cliente_dueno_clave", postgresql_nulls_not_distinct=True),

)

preguntas_clave = Table(
    "preguntas_clave",
    metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    Column("semilla_chunk_id", Text, nullable=False, unique=True),
    Column("doc_id", Text, nullable=False),
    Column("estado", Text, nullable=False),
    Column("puntaje", Float, nullable=False, server_default="0"),
    Column("recuperaciones", Integer, nullable=False, server_default="0"),
    Column("posicion", Integer),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("actualizada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),

    CheckConstraint("estado IN ('activa', 'archivada', 'obsoleta', 'fallida')", name="preguntas_clave_estado"),
)

pregunta_clave_chunks = Table(
    "pregunta_clave_chunks",
    metadata,
    Column("pregunta_id", Uuid, ForeignKey("preguntas_clave.id", ondelete="CASCADE"), primary_key=True),
    Column("chunk_id", Text, primary_key=True),
    Column("doc_id", Text, nullable=False),
    Column("orden", Integer, nullable=False),
)

pregunta_clave_variantes = Table(
    "pregunta_clave_variantes",
    metadata,
    Column("pregunta_id", Uuid, ForeignKey("preguntas_clave.id", ondelete="CASCADE"), primary_key=True),
    Column("numero", Integer, primary_key=True),
    Column("texto", Text, nullable=False),
    Column("creada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),

    CheckConstraint("numero BETWEEN 1 AND 5", name="pregunta_clave_variantes_numero"),

)

preguntas_clave_usadas = Table(
    "preguntas_clave_usadas",
    metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    *_owner_columns(),
    Column("pregunta_id", Uuid, ForeignKey("preguntas_clave.id", ondelete="CASCADE"), nullable=False),
    Column("numero", Integer, nullable=False),
    Column("consulta_id", Uuid),
    Column("usada_en", DateTime(timezone=True), nullable=False, server_default=func.now()),

    Index("preguntas_clave_usadas_dueno", "cliente_id", "api_key_id"),
)


LATENCY_COLUMNS = {
    "total": "latencia_total_ms",
    "embedding": "latencia_embedding_ms",
    "retrieval": "latencia_busqueda_ms",
    "rerank": "latencia_rerank_ms",
    "llm": "latencia_llm_ms",
    "grounding": "latencia_grounding_ms",
}


def build_engine(url: str | None = None) -> Engine:

    return create_engine(url or settings.database_url)


def upsert(conn: Connection, table: Table, rows: list[dict], keys: list[str]) -> int:

    for start in range(0, len(rows), BATCH_SIZE):
        stmt = insert(table).values(rows[start : start + BATCH_SIZE])
        update = {c: stmt.excluded[c] for c in rows[0] if c not in keys}

        conn.execute(
            stmt.on_conflict_do_update(index_elements=keys, set_=update)
                if update
                else stmt.on_conflict_do_nothing(index_elements=keys)
        )

    return len(rows)


def build_role_engine(role: str, url: str | None = None) -> Engine:

    engine = create_engine(
        url or settings.database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 2},
    )

    @event.listens_for(engine, "connect")
    def _set_role(dbapi_connection, _record) -> None:

        with dbapi_connection.cursor() as cursor:
            cursor.execute(f"SET ROLE {role}")

        dbapi_connection.commit()

    return engine


def build_writer_engine(url: str | None = None) -> Engine:

    return build_role_engine("app_writer", url)


def build_history_engine(url: str | None = None) -> Engine:

    return build_role_engine("app_historial", url)


def build_explore_engine(url: str | None = None) -> Engine:

    return build_role_engine("app_explorar", url)


def insert_query(engine: Engine, row: dict, chunk_rows: list[dict], session: dict | None = None) -> None:

    with engine.begin() as conn:

        if row.get("sesion_id"):
            conn.execute(
                insert(sesiones)
                    .values(id=row["sesion_id"], api_key_id=row.get("api_key_id"), **(session or {}))
                    .on_conflict_do_nothing()
            )

        conn.execute(insert(consultas).values(row))

        if chunk_rows:
            conn.execute(insert(consulta_chunks).values(chunk_rows))


def insert_feedback(engine: Engine, row: dict) -> None:

    with engine.begin() as conn:
        conn.execute(insert(feedback).values({"id": uuid.uuid4(), **row}))


def load_active_keys(engine: Engine) -> list[tuple]:

    query = (
        select(
            api_keys.c.id,
            api_keys.c.dueno,
            api_keys.c.hash,
            api_keys.c.limite_por_minuto,
        )
            .where(api_keys.c.revocada_en.is_(None))
    )

    with engine.connect() as conn:
        return [tuple(row) for row in conn.execute(query)]


def _live():

    newer = consultas.alias("newer")

    return ~exists().where(newer.c.reemplaza_id == consultas.c.id)


def session_context(
    engine: Engine,
    sesion_id: uuid.UUID,
    cliente_id: uuid.UUID,
    api_key_id: uuid.UUID | None,
    turns: int = 2,
    replaces: uuid.UUID | None = None,
) -> dict | None:

    with engine.connect() as conn:
        owner = conn.execute(
            select(sesiones.c.cliente_id, sesiones.c.api_key_id, sesiones.c.borrada_en).where(sesiones.c.id == sesion_id)
        ).one_or_none()

        if owner is None:
            return None

        if owner.cliente_id != cliente_id or owner.api_key_id != api_key_id or owner.borrada_en is not None:
            return {"owned": False, "history": [], "next_turno": None, "conflict": False}

        last = conn.execute(
            select(consultas.c.id, consultas.c.turno)
                .where(consultas.c.sesion_id == sesion_id, _live())
                .order_by(consultas.c.turno.desc(), consultas.c.creada_en.desc())
                .limit(1)
        ).one_or_none()

        if replaces is not None and (last is None or last.id != replaces):
            return {"owned": True, "history": [], "next_turno": None, "conflict": True}

        turno = last.turno if replaces is not None else (last.turno if last else 0) + 1
        context = conn.execute(
            select(consultas.c.id, consultas.c.pregunta, consultas.c.respuesta)
                .where(
                    consultas.c.sesion_id == sesion_id,
                    consultas.c.estado == 200,
                    consultas.c.respuesta.is_not(None),
                    consultas.c.turno < turno,
                    _live(),
                )
                .order_by(consultas.c.turno.desc())
                .limit(turns)
        ).all()
        previous_sources = bool(context) and conn.execute(
            select(exists().where(consulta_chunks.c.consulta_id == context[0].id))
        ).scalar()

    return {
        "owned": True,
        "history": [(row.pregunta, row.respuesta) for row in reversed(context)],
        "next_turno": turno,
        "conflict": False,
        "previous_sources": bool(previous_sources),
    }


def _owned(cliente_id: uuid.UUID, api_key_id: uuid.UUID | None):

    return (
        sesiones.c.cliente_id == cliente_id,
        sesiones.c.api_key_id.is_not_distinct_from(api_key_id),
        sesiones.c.borrada_en.is_(None),
    )


def list_sessions(
    engine: Engine,
    cliente_id: uuid.UUID,
    api_key_id: uuid.UUID | None,
    limit: int = 20,
    before: datetime | None = None,
) -> list[dict]:

    answered = (
        select(
            consultas.c.sesion_id,
            func.max(consultas.c.creada_en).label("ultima"),
            func.count().label("turnos"),
        )
            .where(consultas.c.estado == 200, _live())
            .group_by(consultas.c.sesion_id)
            .subquery()
    )
    actualizada = func.coalesce(answered.c.ultima, sesiones.c.creada_en).label("actualizada_en")
    query = (
        select(
            sesiones.c.id,
            sesiones.c.titulo,
            sesiones.c.creada_en,
            actualizada,
            func.coalesce(answered.c.turnos, 0).label("turnos"),
        )
            .outerjoin(answered, answered.c.sesion_id == sesiones.c.id)
            .where(*_owned(cliente_id, api_key_id))
            .order_by(actualizada.desc())
            .limit(limit)
    )

    if before is not None:
        query = query.where(func.coalesce(answered.c.ultima, sesiones.c.creada_en) < before)

    with engine.connect() as conn:
        return [dict(row._mapping) for row in conn.execute(query)]


def get_session(engine: Engine, sesion_id: uuid.UUID, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None) -> dict | None:

    with engine.connect() as conn:
        session = conn.execute(
            select(sesiones.c.id, sesiones.c.titulo).where(sesiones.c.id == sesion_id, *_owned(cliente_id, api_key_id))
        ).one_or_none()

        if session is None:
            return None

        turns = conn.execute(
            select(
                consultas.c.id,
                consultas.c.turno,
                consultas.c.pregunta,
                consultas.c.respuesta,
                consultas.c.abstencion,
                consultas.c.creada_en,
                consultas.c.pregunta_reescrita,
                consultas.c.tokens_entrada,
                consultas.c.tokens_salida,
                consultas.c.proveedor,
                consultas.c.modelo,
                consultas.c.pipeline_version,
                consultas.c.prompt_version,
                consultas.c.ruta,
                consultas.c.ruta_confianza,
                *[consultas.c[column] for column in LATENCY_COLUMNS.values()],
            )
                .where(consultas.c.sesion_id == sesion_id, consultas.c.estado == 200, _live())
                .order_by(consultas.c.turno, consultas.c.creada_en)
        ).all()
        cited = conn.execute(
            select(consulta_chunks)
                .where(consulta_chunks.c.consulta_id.in_([t.id for t in turns]))
                .order_by(consulta_chunks.c.consulta_id, consulta_chunks.c.posicion)
        ).all() if turns else []

    citations: dict[uuid.UUID, list[dict]] = {}

    for row in cited:
        citations.setdefault(row.consulta_id, []).append(
            {
                "chunk_id": row.chunk_id,
                "doc_id": row.doc_id,
                "score": row.score,
                "texto": row.texto,
                "tablas": json.loads(row.tablas) if row.tablas else [],
            }
        )

    return {
        "id": session.id,
        "titulo": session.titulo,
        "turnos": [
            {
                "consulta_id": t.id,
                "turno": t.turno,
                "pregunta": t.pregunta,
                "respuesta": t.respuesta,
                "abstencion": t.abstencion,
                "citas": citations.get(t.id, []),
                "creada_en": t.creada_en,
                "pregunta_reescrita": t.pregunta_reescrita,
                "tokens_entrada": t.tokens_entrada,
                "tokens_salida": t.tokens_salida,
                "proveedor": t.proveedor,
                "modelo": t.modelo,
                "pipeline_version": t.pipeline_version,
                "prompt_version": t.prompt_version,
                "ruta": t.ruta,
                "ruta_confianza": t.ruta_confianza,
                "latencias_ms": {
                    stage: getattr(t, column)
                        for stage, column in LATENCY_COLUMNS.items()
                        if getattr(t, column) is not None
                },
            }
                for t in turns
        ],
    }


def update_session(
    engine: Engine,
    sesion_id: uuid.UUID,
    cliente_id: uuid.UUID,
    api_key_id: uuid.UUID | None,
    values: dict,
) -> bool:

    with engine.begin() as conn:
        result = conn.execute(
            sesiones.update().where(sesiones.c.id == sesion_id, *_owned(cliente_id, api_key_id)).values(values)
        )

    return result.rowcount == 1


def accept_suggestion(engine: Engine, consulta_id: uuid.UUID, api_key_id: uuid.UUID | None) -> bool:

    with engine.begin() as conn:
        result = conn.execute(
            consultas.update()
                .where(
                    consultas.c.id == consulta_id,
                    consultas.c.sugerencia.is_not(None),
                    consultas.c.api_key_id.is_not_distinct_from(api_key_id),
                )
                .values(sugerencia_aceptada_en=func.coalesce(consultas.c.sugerencia_aceptada_en, func.now()))
        )

    return result.rowcount > 0


def _client(table: Table, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None):

    return (table.c.cliente_id == cliente_id, table.c.api_key_id.is_not_distinct_from(api_key_id))


def retrieval_rows(engine: Engine, days: int = 30) -> list[dict]:

    query = (
        select(consulta_chunks.c.chunk_id, consulta_chunks.c.doc_id, consultas.c.pregunta, consultas.c.pregunta_reescrita)
            .join(consultas, consultas.c.id == consulta_chunks.c.consulta_id)
            .where(
                consultas.c.ruta == "corpus",
                consultas.c.abstencion.is_(False),
                consultas.c.estado == 200,
                consultas.c.creada_en >= func.now() - timedelta(days=days),
            )
    )

    with engine.connect() as conn:
        return [dict(row._mapping) for row in conn.execute(query)]


def list_vocabulary(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None) -> list[dict]:

    query = (
        select(
            vocabulario_cliente.c.id,
            vocabulario_cliente.c.termino,
            vocabulario_cliente.c.clave,
            vocabulario_cliente.c.concepto,
            vocabulario_cliente.c.accion,
        )
            .where(*_client(vocabulario_cliente, cliente_id, api_key_id))
            .order_by(vocabulario_cliente.c.termino)
    )

    with engine.connect() as conn:
        return [dict(row._mapping) for row in conn.execute(query)]


def list_user_summaries(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None, doc_id: str) -> list[dict]:

    query = (
        select(resumenes_cliente.c.id, resumenes_cliente.c.titulo, resumenes_cliente.c.markdown)
            .where(*_client(resumenes_cliente, cliente_id, api_key_id), resumenes_cliente.c.doc_id == doc_id)
            .order_by(resumenes_cliente.c.creada_en)
    )

    with engine.connect() as conn:
        return [{**dict(row._mapping), "id": str(row.id), "propio": True} for row in conn.execute(query)]


FOLDER_LIMIT = 100
TERM_LIMIT = 500


class LimitReached(Exception):
    pass


class AlreadyExists(Exception):
    pass


def list_folders(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None) -> list[dict]:

    query = (
        select(carpetas.c.id, carpetas.c.nombre, carpetas.c.creada_en, carpetas.c.actualizada_en)
            .where(*_client(carpetas, cliente_id, api_key_id))
            .order_by(carpetas.c.actualizada_en.desc())
    )
    members = (
        select(carpeta_documentos.c.carpeta_id, carpeta_documentos.c.doc_id)
            .join(carpetas, carpetas.c.id == carpeta_documentos.c.carpeta_id)
            .where(*_client(carpetas, cliente_id, api_key_id))
            .order_by(carpeta_documentos.c.agregado_en)
    )

    with engine.connect() as conn:
        folders = [dict(row._mapping) | {"documentos": []} for row in conn.execute(query)]
        by_id = {f["id"]: f for f in folders}

        for row in conn.execute(members):
            by_id[row.carpeta_id]["documentos"].append(row.doc_id)

    return folders


def _count(conn: Connection, table: Table, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None) -> int:

    return conn.execute(select(func.count()).select_from(table).where(*_client(table, cliente_id, api_key_id))).scalar()


def _name_taken(conn: Connection, cliente_id, api_key_id, nombre: str, exclude: uuid.UUID | None = None) -> bool:

    query = select(carpetas.c.id).where(*_client(carpetas, cliente_id, api_key_id), func.lower(carpetas.c.nombre) == nombre.lower())

    if exclude is not None:
        query = query.where(carpetas.c.id != exclude)

    return conn.execute(query).first() is not None


def create_folder(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None, nombre: str) -> dict:

    with engine.begin() as conn:
        if _count(conn, carpetas, cliente_id, api_key_id) >= FOLDER_LIMIT:
            raise LimitReached(f"Se alcanzó el límite de {FOLDER_LIMIT} carpetas.")

        if _name_taken(conn, cliente_id, api_key_id, nombre):
            raise AlreadyExists("Ya existe una carpeta con ese nombre.")

        row = conn.execute(
            insert(carpetas)
                .values(cliente_id=cliente_id, api_key_id=api_key_id, nombre=nombre)
                .returning(carpetas.c.id, carpetas.c.nombre, carpetas.c.creada_en, carpetas.c.actualizada_en)
        ).one()

    return dict(row._mapping) | {"documentos": []}


def rename_folder(engine: Engine, carpeta_id: uuid.UUID, cliente_id, api_key_id, nombre: str) -> bool:

    with engine.begin() as conn:
        if _name_taken(conn, cliente_id, api_key_id, nombre, exclude=carpeta_id):
            raise AlreadyExists("Ya existe una carpeta con ese nombre.")

        result = conn.execute(
            carpetas.update()
                .where(carpetas.c.id == carpeta_id, *_client(carpetas, cliente_id, api_key_id))
                .values(nombre=nombre, actualizada_en=func.now())
        )

    return result.rowcount == 1


def delete_folder(engine: Engine, carpeta_id: uuid.UUID, cliente_id, api_key_id) -> bool:

    with engine.begin() as conn:
        result = conn.execute(carpetas.delete().where(carpetas.c.id == carpeta_id, *_client(carpetas, cliente_id, api_key_id)))

    return result.rowcount == 1


def _touch_folder(conn: Connection, carpeta_id: uuid.UUID, cliente_id, api_key_id) -> bool:

    result = conn.execute(
        carpetas.update()
            .where(carpetas.c.id == carpeta_id, *_client(carpetas, cliente_id, api_key_id))
            .values(actualizada_en=func.now())
    )

    return result.rowcount == 1


def add_to_folder(engine: Engine, carpeta_id: uuid.UUID, cliente_id, api_key_id, doc_id: str) -> bool:

    with engine.begin() as conn:
        if not _touch_folder(conn, carpeta_id, cliente_id, api_key_id):
            return False

        conn.execute(insert(carpeta_documentos).values(carpeta_id=carpeta_id, doc_id=doc_id).on_conflict_do_nothing())

    return True


def remove_from_folder(engine: Engine, carpeta_id: uuid.UUID, cliente_id, api_key_id, doc_id: str) -> bool:

    with engine.begin() as conn:
        if not _touch_folder(conn, carpeta_id, cliente_id, api_key_id):
            return False

        result = conn.execute(
            carpeta_documentos.delete().where(carpeta_documentos.c.carpeta_id == carpeta_id, carpeta_documentos.c.doc_id == doc_id)
        )

    return result.rowcount == 1


VOCABULARY_COLUMNS = (
    vocabulario_cliente.c.id,
    vocabulario_cliente.c.termino,
    vocabulario_cliente.c.clave,
    vocabulario_cliente.c.concepto,
    vocabulario_cliente.c.accion,
)


def _key_taken(conn: Connection, cliente_id, api_key_id, clave: str, exclude: uuid.UUID | None = None) -> bool:

    query = select(vocabulario_cliente.c.id).where(*_client(vocabulario_cliente, cliente_id, api_key_id), vocabulario_cliente.c.clave == clave)

    if exclude is not None:
        query = query.where(vocabulario_cliente.c.id != exclude)

    return conn.execute(query).first() is not None


def create_term(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None, values: dict) -> dict:

    with engine.begin() as conn:
        if _count(conn, vocabulario_cliente, cliente_id, api_key_id) >= TERM_LIMIT:
            raise LimitReached(f"Se alcanzó el límite de {TERM_LIMIT} términos.")

        if _key_taken(conn, cliente_id, api_key_id, values["clave"]):
            raise AlreadyExists("Ese término ya está en tu vocabulario.")

        row = conn.execute(
            insert(vocabulario_cliente)
                .values(cliente_id=cliente_id, api_key_id=api_key_id, **values)
                .returning(*VOCABULARY_COLUMNS)
        ).one()

    return dict(row._mapping)


def update_term(engine: Engine, termino_id: uuid.UUID, cliente_id, api_key_id, values: dict) -> dict | None:

    with engine.begin() as conn:
        if "clave" in values and _key_taken(conn, cliente_id, api_key_id, values["clave"], exclude=termino_id):
            raise AlreadyExists("Ese término ya está en tu vocabulario.")

        row = conn.execute(
            vocabulario_cliente.update()
                .where(vocabulario_cliente.c.id == termino_id, *_client(vocabulario_cliente, cliente_id, api_key_id))
                .values(**values, actualizada_en=func.now())
                .returning(*VOCABULARY_COLUMNS)
        ).one_or_none()

    return dict(row._mapping) if row else None


def delete_term(engine: Engine, termino_id: uuid.UUID, cliente_id, api_key_id) -> bool:

    with engine.begin() as conn:
        result = conn.execute(
            vocabulario_cliente.delete().where(vocabulario_cliente.c.id == termino_id, *_client(vocabulario_cliente, cliente_id, api_key_id))
        )

    return result.rowcount == 1


DOCUMENT_LIMIT = 50
SUMMARY_LIMIT = 20
USER_DOCUMENT_COLUMNS = (
    documentos_cliente.c.id,
    documentos_cliente.c.doc_id,
    documentos_cliente.c.nombre,
    documentos_cliente.c.markdown,
    documentos_cliente.c.palabras,
    documentos_cliente.c.creada_en,
)


def list_user_documents(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None) -> list[dict]:

    query = select(*USER_DOCUMENT_COLUMNS).where(*_client(documentos_cliente, cliente_id, api_key_id)).order_by(documentos_cliente.c.creada_en)

    with engine.connect() as conn:
        return [dict(row._mapping) for row in conn.execute(query)]


def get_user_document(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None, nombre: str) -> dict | None:

    query = select(*USER_DOCUMENT_COLUMNS).where(*_client(documentos_cliente, cliente_id, api_key_id), documentos_cliente.c.nombre == nombre)

    with engine.connect() as conn:
        row = conn.execute(query).one_or_none()

    return dict(row._mapping) if row else None


def create_user_document(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None, values: dict, doc_id_for) -> dict:

    row_id = uuid.uuid4()

    with engine.begin() as conn:
        if _count(conn, documentos_cliente, cliente_id, api_key_id) >= DOCUMENT_LIMIT:
            raise LimitReached(f"Se alcanzó el límite de {DOCUMENT_LIMIT} documentos.")

        taken = select(documentos_cliente.c.id).where(
            *_client(documentos_cliente, cliente_id, api_key_id), documentos_cliente.c.nombre == values["nombre"]
        )

        if conn.execute(taken).first() is not None:
            raise AlreadyExists("Ya subiste un documento con ese nombre.")

        row = conn.execute(
            insert(documentos_cliente)
                .values(id=row_id, cliente_id=cliente_id, api_key_id=api_key_id, doc_id=doc_id_for(row_id), **values)
                .returning(*USER_DOCUMENT_COLUMNS)
        ).one()

    return dict(row._mapping)


def delete_user_document(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None, doc_id: str) -> bool:

    own_folders = select(carpetas.c.id).where(*_client(carpetas, cliente_id, api_key_id))

    with engine.begin() as conn:
        result = conn.execute(
            documentos_cliente.delete().where(*_client(documentos_cliente, cliente_id, api_key_id), documentos_cliente.c.doc_id == doc_id)
        )
        conn.execute(
            carpeta_documentos.delete().where(carpeta_documentos.c.doc_id == doc_id, carpeta_documentos.c.carpeta_id.in_(own_folders))
        )
        conn.execute(
            resumenes_cliente.delete().where(*_client(resumenes_cliente, cliente_id, api_key_id), resumenes_cliente.c.doc_id == doc_id)
        )

    return result.rowcount == 1


def create_user_summary(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None, values: dict) -> dict:

    with engine.begin() as conn:
        count = conn.execute(
            select(func.count())
                .select_from(resumenes_cliente)
                .where(*_client(resumenes_cliente, cliente_id, api_key_id), resumenes_cliente.c.doc_id == values["doc_id"])
        ).scalar()

        if count >= SUMMARY_LIMIT:
            raise LimitReached(f"Se alcanzó el límite de {SUMMARY_LIMIT} resúmenes por documento.")

        row = conn.execute(
            insert(resumenes_cliente)
                .values(cliente_id=cliente_id, api_key_id=api_key_id, **values)
                .returning(resumenes_cliente.c.id, resumenes_cliente.c.titulo, resumenes_cliente.c.markdown)
        ).one()

    return {**dict(row._mapping), "id": str(row.id), "propio": True}


def update_user_summary(engine: Engine, resumen_id: uuid.UUID, cliente_id, api_key_id, values: dict) -> dict | None:

    with engine.begin() as conn:
        row = conn.execute(
            resumenes_cliente.update()
                .where(resumenes_cliente.c.id == resumen_id, *_client(resumenes_cliente, cliente_id, api_key_id))
                .values(**values, actualizada_en=func.now())
                .returning(resumenes_cliente.c.id, resumenes_cliente.c.titulo, resumenes_cliente.c.markdown)
        ).one_or_none()

    return {**dict(row._mapping), "id": str(row.id), "propio": True} if row else None


def delete_user_summary(engine: Engine, resumen_id: uuid.UUID, cliente_id, api_key_id) -> bool:

    with engine.begin() as conn:
        result = conn.execute(
            resumenes_cliente.delete().where(resumenes_cliente.c.id == resumen_id, *_client(resumenes_cliente, cliente_id, api_key_id))
        )

    return result.rowcount == 1


def load_key_questions(engine: Engine) -> list[dict]:

    first = (
        select(pregunta_clave_variantes.c.pregunta_id, pregunta_clave_variantes.c.texto)
            .where(pregunta_clave_variantes.c.numero == 1)
            .subquery()
    )
    query = (
        select(
            preguntas_clave.c.id,
            preguntas_clave.c.semilla_chunk_id,
            preguntas_clave.c.doc_id,
            preguntas_clave.c.estado,
            preguntas_clave.c.puntaje,
            preguntas_clave.c.recuperaciones,
            preguntas_clave.c.posicion,
            first.c.texto,
        )
            .outerjoin(first, first.c.pregunta_id == preguntas_clave.c.id)
    )
    chunk_rows = select(pregunta_clave_chunks).order_by(pregunta_clave_chunks.c.pregunta_id, pregunta_clave_chunks.c.orden)

    with engine.connect() as conn:
        found = {row.id: dict(row._mapping) | {"chunks": []} for row in conn.execute(query)}

        for row in conn.execute(chunk_rows):
            if row.pregunta_id in found:
                found[row.pregunta_id]["chunks"].append({"chunk_id": row.chunk_id, "doc_id": row.doc_id})

    return list(found.values())


def _replace_key_question(conn: Connection, entry: dict) -> uuid.UUID:

    row_id = conn.execute(
        insert(preguntas_clave)
            .values(
                semilla_chunk_id=entry["semilla"],
                doc_id=entry["doc_id"],
                estado=entry["estado"],
                puntaje=entry["recuperaciones"],
                recuperaciones=entry["recuperaciones"],
                posicion=entry.get("posicion"),
            )
            .on_conflict_do_update(
                index_elements=["semilla_chunk_id"],
                set_={
                    "doc_id": entry["doc_id"],
                    "estado": entry["estado"],
                    "puntaje": entry["recuperaciones"],
                    "recuperaciones": entry["recuperaciones"],
                    "posicion": entry.get("posicion"),
                    "actualizada_en": func.now(),
                },
            )
            .returning(preguntas_clave.c.id)
    ).scalar_one()
    conn.execute(pregunta_clave_chunks.delete().where(pregunta_clave_chunks.c.pregunta_id == row_id))
    conn.execute(pregunta_clave_variantes.delete().where(pregunta_clave_variantes.c.pregunta_id == row_id))

    if entry.get("chunks"):
        conn.execute(
            insert(pregunta_clave_chunks).values(
                [{"pregunta_id": row_id, "chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "orden": i} for i, c in enumerate(entry["chunks"])]
            )
        )

    if entry.get("texto"):
        conn.execute(insert(pregunta_clave_variantes).values(pregunta_id=row_id, numero=1, texto=entry["texto"]))

    return row_id


def save_key_window(engine: Engine, window: list[dict], failed: list[dict], obsolete: list[uuid.UUID]) -> None:

    with engine.begin() as conn:
        for entry in failed:
            _replace_key_question(conn, entry | {"estado": "fallida", "posicion": None})

        if obsolete:
            conn.execute(
                preguntas_clave.update()
                    .where(preguntas_clave.c.id.in_(obsolete))
                    .values(estado="obsoleta", posicion=None, actualizada_en=func.now())
            )

        kept = [entry["id"] for entry in window if entry.get("id")]
        conn.execute(
            preguntas_clave.update()
                .where(preguntas_clave.c.estado == "activa", preguntas_clave.c.id.not_in(kept) if kept else text("true"))
                .values(estado="archivada", posicion=None, actualizada_en=func.now())
        )

        for position, entry in enumerate(window, 1):
            if entry.get("id"):
                conn.execute(
                    preguntas_clave.update()
                        .where(preguntas_clave.c.id == entry["id"])
                        .values(
                            estado="activa",
                            posicion=position,
                            puntaje=entry["recuperaciones"],
                            recuperaciones=entry["recuperaciones"],
                            actualizada_en=func.now(),
                        )
                )
            else:
                _replace_key_question(conn, entry | {"estado": "activa", "posicion": position})


def key_variants(engine: Engine) -> dict[uuid.UUID, dict[int, str]]:

    query = select(pregunta_clave_variantes.c.pregunta_id, pregunta_clave_variantes.c.numero, pregunta_clave_variantes.c.texto)

    with engine.connect() as conn:
        found: dict[uuid.UUID, dict[int, str]] = {}

        for row in conn.execute(query):
            found.setdefault(row.pregunta_id, {})[row.numero] = row.texto

    return found


def add_key_variant(engine: Engine, pregunta_id: uuid.UUID, numero: int, texto: str) -> None:

    with engine.begin() as conn:
        conn.execute(insert(pregunta_clave_variantes).values(pregunta_id=pregunta_id, numero=numero, texto=texto).on_conflict_do_nothing())


def used_key_questions(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None) -> dict[uuid.UUID, set[int]]:

    query = select(preguntas_clave_usadas.c.pregunta_id, preguntas_clave_usadas.c.numero).where(
        *_client(preguntas_clave_usadas, cliente_id, api_key_id)
    )

    with engine.connect() as conn:
        found: dict[uuid.UUID, set[int]] = {}

        for row in conn.execute(query):
            found.setdefault(row.pregunta_id, set()).add(row.numero)

    return found


def record_key_question_use(
    engine: Engine,
    cliente_id: uuid.UUID,
    api_key_id: uuid.UUID | None,
    pregunta_id: uuid.UUID,
    numero: int,
    consulta_id: uuid.UUID | None,
) -> bool:

    with engine.begin() as conn:
        known = conn.execute(select(preguntas_clave.c.id).where(preguntas_clave.c.id == pregunta_id)).first()

        if known is None:
            return False

        conn.execute(
            insert(preguntas_clave_usadas).values(
                cliente_id=cliente_id, api_key_id=api_key_id, pregunta_id=pregunta_id, numero=numero, consulta_id=consulta_id
            )
        )

    return True


def list_all_user_summaries(engine: Engine, cliente_id: uuid.UUID, api_key_id: uuid.UUID | None) -> list[dict]:

    query = (
        select(resumenes_cliente.c.id, resumenes_cliente.c.doc_id, resumenes_cliente.c.titulo, resumenes_cliente.c.markdown)
            .where(*_client(resumenes_cliente, cliente_id, api_key_id))
            .order_by(resumenes_cliente.c.actualizada_en.desc())
    )

    with engine.connect() as conn:
        return [{**dict(row._mapping), "id": str(row.id), "propio": True} for row in conn.execute(query)]
