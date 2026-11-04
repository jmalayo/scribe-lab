import json
import threading
import uuid

import pytest
import requests
from fastapi.testclient import TestClient

from app import query_log
from app.api import events
from app.deps import get_pipeline
from app.main import app
from app.schemas import QueryRequest
from tests.unit.test_api import RaisingLLM
from tests.unit.test_pipeline import FakeLLM, make_chunk, make_pipeline


def parse(body: str) -> list[tuple[str, dict]]:

    parsed = []

    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        parsed.append((lines["event"], json.loads(lines["data"])))

    return parsed


@pytest.fixture
def saved(monkeypatch):

    rows = []
    monkeypatch.setattr(app.state, "query_log", "writer", raising=False)
    monkeypatch.setattr(app.state, "history", None, raising=False)
    monkeypatch.setattr(query_log, "insert_query", lambda engine, row, chunks, session=None: rows.append(dict(row)))

    return rows


@pytest.fixture
def post():

    def send(pipeline, **body):
        app.dependency_overrides[get_pipeline] = lambda: pipeline
        resp = TestClient(app, raise_server_exceptions=False).post("/v1/query/events", json={"question": "¿qué pasó?"} | body)
        return resp

    yield send
    app.dependency_overrides.clear()


def test_events_report_each_step_and_end_with_the_full_answer(post, saved):

    chunks = [
        make_chunk(0, 0.9) | {"doc_id": "music-tagger/genesis.md"},
        make_chunk(1, 0.8) | {"doc_id": "music-tagger/benchmark.md"},
        make_chunk(2, 0.7) | {"doc_id": "music-tagger/genesis.md"},
    ]
    resp = post(make_pipeline(chunks=chunks))
    received = parse(resp.text)
    steps = [(d["paso"], d["estado"]) for e, d in received if e == "paso"]
    search = next(d for e, d in received if e == "paso" and d["paso"] == "busqueda" and d["estado"] == "hecho")
    result = received[-1]

    assert resp.headers["content-type"].startswith("text/event-stream")
    assert received[0][0] == "meta"
    assert steps == [
        ("lectura", "hecho"),
        ("busqueda", "en_curso"),
        ("busqueda", "hecho"),
        ("reranking", "omitido"),
        ("llm", "en_curso"),
        ("llm", "hecho"),
        ("guardado", "en_curso"),
        ("guardado", "hecho"),
    ]
    assert search["detalle"]["fragmentos"] == 3
    assert search["detalle"]["documentos"] == 2
    assert [(d["nombre"], d["fragmentos"]) for d in search["detalle"]["top"]] == [("genesis.md", 2), ("benchmark.md", 1)]
    assert result[0] == "resultado"
    assert result[1]["answer"] == "respuesta"
    assert result[1]["consulta_id"] == received[0][1]["consulta_id"] == str(saved[0]["id"])
    assert saved[0]["estado"] == 200


def test_a_failure_inside_the_pipeline_is_an_error_event(post, saved):

    resp = post(make_pipeline(llm=RaisingLLM(requests.ConnectionError())))
    received = parse(resp.text)

    assert resp.status_code == 200
    assert received[-1] == ("error", {"status": 503, "detail": "Un servicio interno no está disponible."})
    assert (saved[0]["estado"], saved[0]["error"]) == (503, "ConnectionError")


def test_without_llm_the_request_fails_before_streaming(post, saved):

    from shared.llm import NoLLM

    resp = post(make_pipeline(llm=NoLLM()))

    assert resp.status_code == 503
    assert not resp.headers["content-type"].startswith("text/event-stream")


def run_execute(pipeline, cancelled):

    received = []
    rows = []
    record = {
        "row": {"id": uuid.uuid4(), "turno": None, "estado": None, "pipeline_version": "test", "prompt_version": "v1"},
        "chunks": [],
        "session": None,
        "t0": 0.0,
    }

    def save(engine, rec):
        rows.append(dict(rec["row"]))
        return True

    original = query_log.save
    query_log.save = save

    try:
        events.execute(
            pipeline,
            QueryRequest(question="q"),
            record,
            {"history": []},
            "writer",
            lambda event, data: received.append((event, data)),
            cancelled,
        )
    finally:
        query_log.save = original

    return received, rows


def test_a_query_cancelled_before_the_llm_is_saved_as_499_without_calling_it():

    llm = FakeLLM()
    cancelled = threading.Event()
    cancelled.set()

    received, rows = run_execute(make_pipeline(llm=llm), cancelled)

    assert llm.prompts == []
    assert [e for e, _ in received] == ["meta", "paso", "paso", "paso", "paso"]
    assert (rows[0]["estado"], rows[0]["error"]) == (499, "QueryCancelled")


def test_a_query_cancelled_while_the_llm_answers_is_saved_as_499():

    cancelled = threading.Event()

    class CancellingLLM(FakeLLM):
        def complete(self, prompt):
            cancelled.set()
            return super().complete(prompt)

    _, rows = run_execute(make_pipeline(llm=CancellingLLM()), cancelled)

    assert (rows[0]["estado"], rows[0]["respuesta"]) == (499, "respuesta")


def test_top_documents_are_ranked_by_their_best_fragment():

    chunks = [
        {"doc_id": "a/x.md", "s": 0.2},
        {"doc_id": "a/y.md", "s": 0.5},
        {"doc_id": "a/x.md", "s": 0.9},
        {"doc_id": "a/z.md", "s": 0.1},
    ]

    ranked = events.top_documents(chunks, "s")

    assert [(d["nombre"], d["fragmentos"], d["mejor_score"]) for d in ranked] == [("x.md", 2, 0.9), ("y.md", 1, 0.5), ("z.md", 1, 0.1)]


def test_a_greeting_streams_the_router_step_and_the_fixed_answer(post, saved):

    from shared.router import Router
    from tests.unit.test_pipeline import make_config

    resp = post(make_pipeline(config=make_config(router={"enabled": True}), router=Router(None)), question="buenas")
    received = parse(resp.text)
    steps = [(d["paso"], d["estado"]) for e, d in received if e == "paso"]
    router_step = next(d for e, d in received if e == "paso" and d["paso"] == "enrutador")

    assert steps == [("lectura", "hecho"), ("enrutador", "hecho"), ("guardado", "en_curso"), ("guardado", "hecho")]
    assert router_step["detalle"] == {"ruta": "saludo_cortesia", "ruta_predicha": "saludo_cortesia", "confianza": 1.0, "origen": "regla"}
    assert received[-1][1]["route"] == "saludo_cortesia"
    assert saved[0]["ruta"] == "saludo_cortesia"
