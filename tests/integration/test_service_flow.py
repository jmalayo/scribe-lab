import hashlib
import re
import uuid

import numpy as np
import pytest
from alembic import command
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import text

from app.auth import KeyStore
from app.deps import get_pipeline
from app.main import app
from app.manage_keys import create
from mcp_server import tools
from shared import ingest
from shared.db import build_history_engine, build_writer_engine, load_active_keys
from shared.ingest import Chunk, sync_index
from shared.pipeline import Pipeline
from shared.settings import settings
from tests.unit.test_pipeline import FakeLLM, make_config

DIM = 64

CHUNKS = [
    Chunk("c-forest", "music-tagger/benchmark.md", "music-tagger", "Random Forest obtuvo 48.9 de balanced accuracy", 0),
    Chunk("c-hpss", "music-tagger/genesis.md", "music-tagger", "HPSS separa la parte armónica de la percusiva", 0),
    Chunk("c-fetch", "music-tagger/fetch.md", "music-tagger", "El motor descarga audio de forma asíncrona", 0),
]


class HashEmbedder:

    def get_dimension(self) -> int:
        return DIM

    def encode(self, texts, normalize_embeddings=False):

        single = isinstance(texts, str)
        vectors = np.zeros((1 if single else len(texts), DIM), dtype=np.float32)

        for row, sentence in enumerate([texts] if single else texts):
            for word in re.findall(r"\w+", sentence.lower()):
                vectors[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0

        vectors /= np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)

        return vectors[0] if single else vectors


@pytest.fixture
def qdrant(monkeypatch):

    client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=5)

    try:
        client.get_collections()
    except Exception:
        pytest.skip(f"Qdrant no responde en {settings.qdrant_host}:{settings.qdrant_port}")

    alias = f"it_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(ingest, "get_embedder", lambda: HashEmbedder())

    yield client, alias

    for collection in client.get_collections().collections:
        if collection.name.startswith(f"{alias}__"):
            client.delete_collection(collection.name)


@pytest.fixture
def indexed(qdrant):

    client, alias = qdrant
    result = sync_index(client, CHUNKS, alias=alias, config={"embedding_model": "hash-64"})
    pipeline = Pipeline(make_config(collection=alias, top_k=2), client, HashEmbedder(), FakeLLM(), None, None)

    return pipeline, result


@pytest.fixture
def service(db, indexed, monkeypatch):

    config, engine = db
    command.upgrade(config, "servicio@head")

    with engine.begin() as conn:
        key = create(conn, "integracion", 60)

    url = engine.url.render_as_string(hide_password=False)
    writer = build_writer_engine(url)
    reader = build_history_engine(url)
    pipeline, _ = indexed

    monkeypatch.setattr(app.state, "api_keys", KeyStore(lambda: load_active_keys(writer)), raising=False)
    monkeypatch.setattr(app.state, "query_log", writer, raising=False)
    monkeypatch.setattr(app.state, "history", reader, raising=False)
    app.dependency_overrides[get_pipeline] = lambda: pipeline

    yield TestClient(app), key, engine

    app.dependency_overrides.clear()
    writer.dispose()
    reader.dispose()


def test_indexing_is_searchable_and_idempotent(indexed, qdrant):

    pipeline, first = indexed
    client, alias = qdrant
    second = sync_index(client, CHUNKS, alias=alias, config={"embedding_model": "hash-64"})

    assert (first["rebuilt"], first["added"]) == (True, 3)
    assert (second["rebuilt"], second["added"], second["deleted"]) == (False, 0, 0)
    assert pipeline.retrieve("¿qué balanced accuracy obtuvo Random Forest?").chunks[0]["doc_id"] == "music-tagger/benchmark.md"


def test_api_requires_the_key_and_records_the_query(service):

    client, key, engine = service

    assert client.post("/v1/query", json={"question": "Random Forest"}).status_code == 401

    resp = client.post(
        "/v1/query",
        json={"question": "¿Qué separa HPSS?", "session_id": str(uuid.uuid4())},
        headers={"X-API-Key": key},
    )

    assert resp.status_code == 200
    assert resp.json()["citations"][0]["doc_id"] == "music-tagger/genesis.md"

    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT c.estado, c.turno, k.dueno, (SELECT count(*) FROM consulta_chunks) "
                "FROM consultas c JOIN api_keys k ON k.id = c.api_key_id"
            )
        ).one()

    assert tuple(row) == (200, 1, "integracion", 2)


def test_feedback_is_stored_for_the_recorded_query(service):

    client, key, engine = service
    headers = {"X-API-Key": key}
    consulta = client.post("/v1/query", json={"question": "¿Qué separa HPSS?"}, headers=headers).json()["consulta_id"]

    resp = client.post("/v1/feedback", json={"consulta_id": consulta, "valor": 1}, headers=headers)

    assert resp.status_code == 204

    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT f.valor, c.pregunta FROM feedback f JOIN consultas c ON c.id = f.consulta_id")
        ).one()

    assert tuple(row) == (1, "¿Qué separa HPSS?")


def test_mcp_tool_reaches_the_api_with_its_key(service, monkeypatch):

    client, key, _ = service

    def post(url, json, timeout, headers=None):
        return client.post(url.removeprefix(settings.scribe_api_url), json=json, headers=headers)

    monkeypatch.setattr(tools.httpx, "post", post)
    monkeypatch.setattr(tools.settings, "scribe_api_key", key)

    found = tools.buscar_documentos("descarga de audio asíncrona", top_k=1)

    assert [c["doc_id"] for c in found] == ["music-tagger/fetch.md"]

    monkeypatch.setattr(tools.settings, "scribe_api_key", "sk_scribe_invalida")

    with pytest.raises(RuntimeError, match="401"):
        tools.buscar_documentos("audio")


def test_a_stored_session_numbers_its_turns_and_belongs_to_its_client(service):

    client, key, engine = service
    session = str(uuid.uuid4())
    owner = {"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())}

    for question in ("¿Qué separa HPSS?", "¿Y qué descarga el motor?"):
        resp = client.post("/v1/query", json={"question": question, "session_id": session}, headers=owner)
        assert resp.status_code == 200

    other = client.post(
        "/v1/query",
        json={"question": "¿Y Random Forest?", "session_id": session},
        headers={"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())},
    )

    assert other.status_code == 404

    with engine.connect() as conn:
        turns = conn.execute(
            text("SELECT turno, pregunta FROM consultas WHERE sesion_id = :s ORDER BY turno"), {"s": session}
        ).all()
        stored = conn.execute(
            text("SELECT cliente_id, titulo FROM sesiones WHERE id = :s"), {"s": session}
        ).one()
        texts = conn.execute(
            text("SELECT count(*) FROM consulta_chunks WHERE texto IS NOT NULL AND tablas = '[]'")
        ).scalar()

    assert [tuple(t) for t in turns] == [(1, "¿Qué separa HPSS?"), (2, "¿Y qué descarga el motor?")]
    assert (str(stored.cliente_id), stored.titulo) == (owner["X-Client-Id"], "¿Qué separa HPSS?")
    assert texts == 4


def test_sessions_can_be_listed_opened_renamed_and_deleted(service):

    client, key, _ = service
    owner = {"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())}
    stranger = {"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())}
    first, second = str(uuid.uuid4()), str(uuid.uuid4())

    client.post("/v1/query", json={"question": "¿Qué separa HPSS?", "session_id": first}, headers=owner)
    client.post("/v1/query", json={"question": "¿Y qué descarga el motor?", "session_id": first}, headers=owner)
    client.post("/v1/query", json={"question": "¿Qué obtuvo Random Forest?", "session_id": second}, headers=owner)

    listed = client.get("/v1/sessions", headers=owner).json()

    assert [(s["id"], s["turnos"], s["titulo"]) for s in listed] == [
        (second, 1, "¿Qué obtuvo Random Forest?"),
        (first, 2, "¿Qué separa HPSS?"),
    ]
    assert client.get("/v1/sessions", headers=stranger).json() == []
    assert [s["id"] for s in client.get(f"/v1/sessions?before={listed[0]['actualizada_en']}", headers=owner).json()] == [first]

    detail = client.get(f"/v1/sessions/{first}", headers=owner).json()

    assert [t["pregunta"] for t in detail["turnos"]] == ["¿Qué separa HPSS?", "¿Y qué descarga el motor?"]
    assert detail["turnos"][0]["citas"][0]["doc_id"] == "music-tagger/genesis.md"
    assert detail["turnos"][0]["citas"][0]["texto"].startswith("HPSS separa")
    assert detail["turnos"][0]["latencias_ms"]["total"] > 0
    assert (detail["turnos"][0]["tokens_entrada"], detail["turnos"][0]["modelo"]) == (11, "fake-model")
    assert client.get(f"/v1/sessions/{first}", headers=stranger).status_code == 404

    assert client.patch(f"/v1/sessions/{first}", json={"titulo": "HPSS"}, headers=stranger).status_code == 404
    assert client.patch(f"/v1/sessions/{first}", json={"titulo": "HPSS"}, headers=owner).status_code == 204
    assert client.get(f"/v1/sessions/{first}", headers=owner).json()["titulo"] == "HPSS"

    assert client.delete(f"/v1/sessions/{first}", headers=owner).status_code == 204
    assert [s["id"] for s in client.get("/v1/sessions", headers=owner).json()] == [second]
    assert client.get(f"/v1/sessions/{first}", headers=owner).status_code == 404
    assert client.post(
        "/v1/query", json={"question": "¿Sigue?", "session_id": first}, headers=owner
    ).status_code == 404


def test_only_the_last_question_can_be_edited_and_the_old_one_disappears(service):

    client, key, engine = service
    owner = {"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())}
    session = str(uuid.uuid4())

    def ask(question, **extra):
        return client.post("/v1/query", json={"question": question, "session_id": session, **extra}, headers=owner)

    first = ask("¿Qué separa HPSS?").json()["consulta_id"]
    second = ask("¿Y Random Forest?").json()["consulta_id"]

    assert ask("Editada", reemplaza_consulta_id=first).status_code == 409

    edited = ask("¿Y qué descarga el motor?", reemplaza_consulta_id=second)

    assert edited.status_code == 200
    assert ask("Otra vez", reemplaza_consulta_id=second).status_code == 409

    detail = client.get(f"/v1/sessions/{session}", headers=owner).json()
    listed = client.get("/v1/sessions", headers=owner).json()

    assert [(t["turno"], t["pregunta"]) for t in detail["turnos"]] == [(1, "¿Qué separa HPSS?"), (2, "¿Y qué descarga el motor?")]
    assert listed[0]["turnos"] == 2

    with engine.connect() as conn:
        stored = conn.execute(
            text("SELECT count(*), count(reemplaza_id) FROM consultas WHERE sesion_id = :s"), {"s": session}
        ).one()

    assert tuple(stored) == (3, 1)
    assert ask("¿Y después?").status_code == 200
    assert [t["turno"] for t in client.get(f"/v1/sessions/{session}", headers=owner).json()["turnos"]] == [1, 2, 3]


def test_query_events_stream_the_steps_and_store_the_turn(service):

    import json

    client, key, _ = service
    owner = {"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())}
    session = str(uuid.uuid4())

    resp = client.post("/v1/query/events", json={"question": "¿Qué separa HPSS?", "session_id": session}, headers=owner)
    received = [
        (block.split("\n")[0].removeprefix("event: "), json.loads(block.split("\n")[1].removeprefix("data: ")))
        for block in resp.text.strip().split("\n\n")
    ]
    search = next(d for e, d in received if e == "paso" and d["paso"] == "busqueda" and d["estado"] == "hecho")

    assert received[-1][0] == "resultado"
    assert search["detalle"]["top"][0]["nombre"] == "genesis.md"
    assert ("paso", {"paso": "guardado", "estado": "hecho", "ms": None, "detalle": {}}) in received
    assert client.get(f"/v1/sessions/{session}", headers=owner).json()["turnos"][0]["pregunta"] == "¿Qué separa HPSS?"


def test_each_turn_stores_and_returns_its_route(service, indexed, monkeypatch):

    from shared.router import Router

    client, key, engine = service
    pipeline, _ = indexed
    monkeypatch.setattr(pipeline, "router", Router(None))
    owner = {"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())}
    session = str(uuid.uuid4())

    greeting = client.post("/v1/query", json={"question": "hola", "session_id": session}, headers=owner).json()
    client.post("/v1/query", json={"question": "¿Qué separa HPSS?", "session_id": session}, headers=owner)
    detail = client.get(f"/v1/sessions/{session}", headers=owner).json()

    assert greeting["route"] == "saludo_cortesia"
    assert "`benchmark.md`" in greeting["answer"]
    assert [(t["ruta"], t["ruta_confianza"], len(t["citas"])) for t in detail["turnos"]] == [
        ("saludo_cortesia", 1.0, 0),
        ("corpus", None, 2),
    ]

    with engine.connect() as conn:
        stored = conn.execute(
            text("SELECT ruta, ruta_predicha, ruta_origen FROM consultas WHERE sesion_id = :s ORDER BY turno"), {"s": session}
        ).all()

    assert [tuple(r) for r in stored] == [
        ("saludo_cortesia", "saludo_cortesia", "regla"),
        ("corpus", "corpus", "sin_clasificador"),
    ]


def test_follow_up_buttons_and_text_shortcuts_reuse_the_stored_turn(service):

    client, key, engine = service
    owner = {"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())}
    session = str(uuid.uuid4())

    first = client.post("/v1/query", json={"question": "¿Qué separa HPSS?", "session_id": session}, headers=owner).json()
    base = f"/v1/sessions/{session}"
    source = client.get(f"{base}/consultas/{first['consulta_id']}/fuente", headers=owner).json()
    table = client.get(f"{base}/consultas/{first['consulta_id']}/tabla", headers=owner).json()
    shortcut = client.post("/v1/query", json={"question": "Mostrar fuente literal", "session_id": session}, headers=owner).json()
    state = client.post("/v1/query", json={"question": "¿Dónde nos quedamos?", "session_id": session}, headers=owner).json()
    foreign = client.get(f"{base}/donde-quedamos", headers={"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())})

    assert source["encontrado"] and "HPSS separa la parte armónica de la percusiva" in source["markdown"]
    assert table == {"tipo": "tabla", "markdown": "Las fuentes de la respuesta anterior no incluyen una tabla de los documentos.", "encontrado": False}
    assert shortcut["route"] == "atajo_fuente" and shortcut["citations"] == []
    assert "HPSS separa la parte armónica de la percusiva" in shortcut["answer"]
    assert state["route"] == "atajo_estado" and "¿Qué separa HPSS?" in state["answer"]
    assert foreign.status_code == 404

    with engine.connect() as conn:
        routes = conn.execute(text("SELECT ruta FROM consultas WHERE sesion_id = :s ORDER BY turno"), {"s": session}).scalars().all()

    assert routes == [None, "atajo_fuente", "atajo_estado"]


def test_a_suggestion_is_stored_and_its_acceptance_recorded(service, indexed, monkeypatch):

    from shared.router import RouteDecision

    client, key, engine = service
    pipeline, _ = indexed
    owner = {"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())}
    monkeypatch.setattr(pipeline, "router", object())
    monkeypatch.setattr(pipeline, "documents", lambda: ["genesis.md", "benchmark.md"])
    monkeypatch.setattr(pipeline, "route", lambda question, on_step: (RouteDecision("corpus", "resumen_documento", 0.97, "clasificador"), None, {}))

    body = client.post("/v1/query", json={"question": "¿De qué trata genesis.md?", "session_id": str(uuid.uuid4())}, headers=owner).json()
    accepted = client.post(f"/v1/consultas/{body['consulta_id']}/sugerencia/aceptar", headers=owner)
    again = client.post(f"/v1/consultas/{body['consulta_id']}/sugerencia/aceptar", headers=owner)

    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT ruta, ruta_predicha, sugerencia, sugerencia_aceptada_en FROM consultas WHERE id = :i"), {"i": body["consulta_id"]}
        ).one()

    assert body["answer"] == "respuesta"
    assert body["suggestion"] == {"ruta": "resumen_documento", "texto": "¿Querías el resumen de `genesis.md`?", "documento": "genesis.md"}
    assert (accepted.status_code, again.status_code) == (204, 204)
    assert (row.ruta, row.ruta_predicha, row.sugerencia) == ("corpus", "resumen_documento", "resumen_documento")
    assert row.sugerencia_aceptada_en is not None


def test_each_query_stores_its_origin(service):

    client, key, engine = service
    session = str(uuid.uuid4())

    client.post("/v1/query", json={"question": "¿Qué separa HPSS?", "session_id": session}, headers={"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())})
    client.post("/v1/query", json={"question": "¿Qué separa HPSS?"}, headers={"X-API-Key": key, "X-Origen": "test"})

    with engine.connect() as conn:
        origins = conn.execute(text("SELECT origen FROM consultas ORDER BY creada_en DESC LIMIT 2")).scalars().all()

    assert origins == ["test", "usuario"]


def test_the_rewrite_waits_for_a_previous_turn_with_sources(service, indexed, monkeypatch):

    from shared.router import Router

    client, key, engine = service
    pipeline, _ = indexed
    monkeypatch.setattr(pipeline, "router", Router(None))
    calls = []
    original = pipeline.run
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: calls.append(k.get("rewrite", True)) or original(*a, **k))
    owner = {"X-API-Key": key, "X-Client-Id": str(uuid.uuid4())}
    session = str(uuid.uuid4())

    for question in ("hola", "¿Y qué podrías mostrarme?", "¿Qué separa HPSS?", "¿Y en genesis?"):
        client.post("/v1/query", json={"question": question, "session_id": session}, headers=owner)

    assert calls == [True, False, True, True]
