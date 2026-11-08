import uuid
from collections import Counter
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.key_questions as module
from app.api import explore
from app.main import app
from shared.explore import Catalog
from shared.key_questions import client_slots, document_zones, parse_questions
from shared.vocabulary import Vocabulary
from tests.unit.test_key_questions import CHUNKS, FakePipeline

A, B, C = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
CLIENT = uuid.UUID("0b7e4f2a-1c3d-4e5f-8a9b-1234567890ab")


def row(row_id, seed, estado="activa", n=4):

    return {"id": row_id, "semilla_chunk_id": seed, "estado": estado, "recuperaciones": n, "posicion": 1, "texto": f"¿{seed}?", "chunks": [{"chunk_id": seed, "doc_id": "lib/a.md"}]}


def test_each_client_sees_the_first_unused_variant_and_used_ones_wait_for_a_new_variant():

    active = [row(A, "s"), row(B, "n1")]
    archived = [row(C, "n2", "archivada", n=9)]
    variants = {A: {1: "¿a1?", 2: "¿a2?"}, B: {1: "¿b1?"}, C: {1: "¿c1?"}}

    shown, needs = client_slots(active, archived, variants, {A: {1}, B: {1}}, window=3)

    assert [(r["id"], n, t) for r, n, t in shown] == [(A, 2, "¿a2?"), (C, 1, "¿c1?")]
    assert [r["id"] for r in needs] == [B]


def test_after_five_variants_the_slot_goes_to_the_next_archived_question():

    variants = {A: {n: f"¿a{n}?" for n in range(1, 6)}, C: {1: "¿c1?"}}

    shown, needs = client_slots([row(A, "s")], [row(C, "n2", "archivada")], variants, {A: {1, 2, 3, 4, 5}}, window=1)

    assert ([r["id"] for r, _, _ in shown], needs) == ([C], [])


def test_document_zones_pick_one_group_per_third_of_the_document():

    chunks = [{"chunk_id": f"c{i}", "doc_id": "d", "chunk_index": i, "text": f"{'HPSS' if i % 3 == 1 else 'texto'} {'x' * 50}"} for i in range(9)]

    zones = document_zones(chunks, Vocabulary.build(chunks))

    assert [[c["chunk_id"] for c in z] for z in zones] == [["c1", "c2"], ["c4", "c5"], ["c7", "c8"]]
    assert document_zones([{"chunk_id": "c", "doc_id": "d", "text": "."}], Vocabulary({})) == []


def test_parse_questions_reads_the_list_or_quoted_strings():

    assert parse_questions('{"preguntas": ["Qué mide HPSS", "¿Y CLAP?"]}') == ["¿Qué mide HPSS?", "¿Y CLAP?"]
    assert parse_questions('roto ["Qué mide HPSS en el segmento"') == ["¿Qué mide HPSS en el segmento?"]


@pytest.fixture
def service(monkeypatch, tmp_path):

    state = {"variants": {A: {1: "¿Qué mide HPSS en el segmento?"}}, "used": {A: {1}}, "added": [], "recorded": []}
    monkeypatch.setattr(module, "key_variants", lambda engine: state["variants"])
    monkeypatch.setattr(module, "used_key_questions", lambda engine, cliente, key: state["used"])
    monkeypatch.setattr(module, "add_key_variant", lambda engine, pid, numero, texto: state["added"].append((pid, numero, texto)))
    monkeypatch.setattr(module, "record_key_question_use", lambda engine, cliente, key, pid, numero, consulta: state["recorded"].append((pid, numero)) or True)
    monkeypatch.setattr(module, "load_key_questions", lambda engine: [row(A, "s")])
    monkeypatch.setattr(module.threading, "Thread", lambda target, name, daemon: SimpleNamespace(start=target))

    return module.KeyQuestions(), Catalog(CHUNKS, str(tmp_path), str(tmp_path)), state


def test_a_new_variant_differs_from_what_the_client_asked(service):

    keys, catalog, state = service
    pipeline = FakePipeline(['{"pregunta": "¿Cuánto tarda el cálculo de la separación en s?"}'], ["s"])

    assert keys.new_variant(pipeline, catalog, "engine", CLIENT, None, row(A, "s")) == "ok"
    assert state["added"] == [(A, 2, "¿Cuánto tarda el cálculo de la separación en s?")]

    repeated = FakePipeline(['{"pregunta": "¿Qué mide HPSS en el segmento s?"}'], ["s"])
    assert keys.new_variant(repeated, catalog, "engine", CLIENT, None, row(A, "s")) == "repetida"


def test_using_a_question_records_it_and_prepares_the_next_variant(service):

    keys, catalog, state = service
    pipeline = FakePipeline(['{"pregunta": "¿Cuánto tarda el cálculo de la separación en s?"}'], ["s"])

    keys.record_use(pipeline, catalog, "engine", CLIENT, None, A, 1, None)

    assert state["recorded"] == [(A, 1)]
    assert [v[1] for v in state["added"]] == [2]
    assert not keys.reformulating


def test_a_typed_question_close_to_a_suggestion_counts_as_used(service):

    keys, catalog, state = service
    state["used"] = {}
    pipeline = FakePipeline(['{"pregunta": "¿Cuánto tarda el cálculo de la separación en s?"}'], ["s"])

    keys.match_typed(pipeline, catalog, "engine", CLIENT, None, "¿qué mide HPSS?", None)
    keys.match_typed(pipeline, catalog, "engine", CLIENT, None, "otra cosa", None)

    assert state["recorded"] == [(A, 1)]


def test_after_query_runs_only_with_a_client_and_a_database(monkeypatch):

    calls = []

    class Service:
        def record_use(self, *args):
            calls.append(("uso", args[-3:]))

        def match_typed(self, *args):
            calls.append(("escrita", args[-2]))

    monkeypatch.setattr(module.threading, "Thread", lambda target, name, daemon: SimpleNamespace(start=target))
    monkeypatch.setattr(module, "shared_catalog", lambda state, pipeline: "catalog")
    state = SimpleNamespace(explore="engine", key_questions=Service())

    module.after_query(state, None, CLIENT, None, "¿hola?", "c1", A, 2)
    module.after_query(state, None, CLIENT, None, "¿qué mide HPSS?", "c2")
    module.after_query(state, None, None, None, "¿anónima?", "c3")
    module.after_query(SimpleNamespace(), None, CLIENT, None, "¿sin base?", "c4")

    assert calls == [("uso", (A, 2, "c1")), ("escrita", "¿qué mide HPSS?")]


@pytest.fixture
def api(tmp_path, monkeypatch):

    from app.deps import get_pipeline

    catalog = Catalog(CHUNKS, str(tmp_path), str(tmp_path))
    pipeline = FakePipeline(['{"preguntas": ["¿Qué mide HPSS en la zona uno?", "What about zone two?"]}'], ["s", "n1"])
    app.dependency_overrides[explore.catalog] = lambda: catalog
    app.dependency_overrides[explore.explore_engine] = lambda: "engine"
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    monkeypatch.setattr(explore, "DOCUMENT_LIMITER", explore.HourlyLimiter(1))

    yield TestClient(app, raise_server_exceptions=False), pipeline
    app.dependency_overrides.clear()


def test_generated_document_questions_are_checked_and_rate_limited(api, monkeypatch):

    client, pipeline = api
    monkeypatch.setattr(explore, "document_zones", lambda chunks, vocabulary: [[CHUNKS[0], CHUNKS[1]], [CHUNKS[2]]])
    headers = {"X-Client-Id": str(CLIENT)}

    first = client.post("/v1/documentos/a.md/preguntas", headers=headers)
    second = client.post("/v1/documentos/a.md/preguntas", headers=headers)

    assert first.status_code == 200
    assert [q["texto"] for q in first.json()] == ["¿Qué mide HPSS en la zona uno?"]
    assert [f["chunk_id"] for f in first.json()[0]["fragmentos"]] == ["s", "n1"]
    assert second.status_code == 429
    assert pipeline.llm.calls == 1


def test_the_window_shows_each_client_their_variants_and_flags_reformulation(api):

    client, _ = api

    class Service:
        reformulating = False

        def check(self, pipeline, catalog, engine):
            return False

        def client_view(self, engine, cliente, key):
            return [(row(A, "s"), 2, "¿a2?")], [row(B, "n1")]

        def ensure_variants(self, *args):
            self.asked = args[-1]

        def active(self, engine):
            return [row(A, "s")]

    service = Service()
    app.dependency_overrides[explore.key_questions] = lambda: service

    window = client.get("/v1/preguntas-clave", headers={"X-Client-Id": str(CLIENT)}).json()
    anonymous = client.get("/v1/preguntas-clave").json()

    assert [(q["texto"], q["variante"]) for q in window["preguntas"]] == [("¿a2?", 2)]
    assert (window["actualizando"], window["reformulando"]) == (True, True)
    assert [r["id"] for r in service.asked] == [B]
    assert [q["texto"] for q in anonymous["preguntas"]] == ["¿s?"]
    assert Counter(q["variante"] for q in anonymous["preguntas"]) == Counter({1: 1})
