import json

import pytest
from fastapi.testclient import TestClient

from app import history, query_log
from app.deps import get_pipeline
from app.main import app
from tests.unit.test_pipeline import make_chunk, make_pipeline

SESSION = "6f1c2d3e-4b5a-4c6d-8e7f-9a0b1c2d3e4f"
CLIENT = "0b7e4f2a-1c3d-4e5f-8a9b-1234567890ab"
BODY_HISTORY = [{"question": "del cuerpo", "answer": "respuesta del cuerpo"}]


@pytest.fixture
def run(monkeypatch):

    saved, calls, seen, seen_owners = [], [], [], []
    pipeline = make_pipeline(chunks=[make_chunk(0, 0.9) | {"tables": [{"text_content": "| a | b |"}]}])
    original = pipeline.run

    def spy(question, top_k=None, history=(), owner=None):
        calls.append(list(history))
        seen_owners.append(owner)
        return original(question, top_k=top_k, history=history, owner=owner)

    pipeline.run = spy
    monkeypatch.setattr(app.state, "query_log", "writer", raising=False)
    monkeypatch.setattr(app.state, "history", "reader", raising=False)
    monkeypatch.setattr(query_log, "insert_query", lambda engine, row, chunks, session=None: saved.append((row, chunks, session)))
    app.dependency_overrides[get_pipeline] = lambda: pipeline

    def post(context=None, headers=None, failure=None, **body):

        def fake_context(engine, sesion_id, cliente_id, api_key_id, turns=2, replaces=None):
            seen.append(replaces)
            if failure:
                raise failure
            return context if context is None else {"conflict": False} | context

        monkeypatch.setattr(history, "session_context", fake_context)
        payload = {"question": "¿Y por qué varía tanto?", "session_id": SESSION, "history": BODY_HISTORY} | body

        return TestClient(app, raise_server_exceptions=False).post("/v1/query", json=payload, headers=headers or {})

    post.seen = seen
    post.owners = seen_owners

    yield post, saved, calls

    app.dependency_overrides.clear()


def test_stored_session_replaces_the_body_history_with_its_last_turns(run):

    post, saved, calls = run
    stored = [("primera", "r1"), ("segunda", "r2")]

    resp = post({"owned": True, "history": stored, "next_turno": 3}, headers={"X-Client-Id": CLIENT})
    [(row, _, session)] = saved

    assert resp.status_code == 200
    assert calls == [stored]
    assert row["turno"] == 3
    assert (str(session["cliente_id"]), session["titulo"]) == (CLIENT, "¿Y por qué varía tanto?")


def test_a_session_of_another_client_is_404_and_not_recorded(run):

    post, saved, calls = run

    resp = post({"owned": False, "history": [], "next_turno": None}, headers={"X-Client-Id": CLIENT})

    assert resp.status_code == 404
    assert resp.json()["detail"] == "No existe la sesión."
    assert (saved, calls) == ([], [])


def test_a_new_session_uses_the_body_history(run):

    post, saved, calls = run

    post(None, headers={"X-Client-Id": CLIENT})
    [(row, _, session)] = saved

    assert calls == [[("del cuerpo", "respuesta del cuerpo")]]
    assert row["turno"] == 2
    assert str(session["cliente_id"]) == CLIENT
    assert post.owners == [f"{CLIENT}:-"]


def test_without_client_id_the_body_history_is_used_and_the_session_has_no_owner(run):

    post, saved, calls = run

    post({"owned": True, "history": [("no", "se usa")], "next_turno": 9})
    [(row, _, session)] = saved

    assert calls == [[("del cuerpo", "respuesta del cuerpo")]]
    assert (row["turno"], session["cliente_id"]) == (2, None)
    assert post.owners == [None]


def test_a_failed_history_read_falls_back_to_the_body(run):

    post, saved, calls = run

    resp = post(headers={"X-Client-Id": CLIENT}, failure=ConnectionRefusedError())

    assert resp.status_code == 200
    assert calls == [[("del cuerpo", "respuesta del cuerpo")]]


def test_an_invalid_client_id_is_a_validation_error(run):

    post, saved, _ = run

    assert post(headers={"X-Client-Id": "no-es-un-uuid"}).status_code == 422
    assert saved == []


def test_each_cited_chunk_keeps_its_text_and_tables(run):

    post, saved, _ = run

    post(None, headers={"X-Client-Id": CLIENT})
    [(_, chunks, _)] = saved

    assert (chunks[0]["texto"], json.loads(chunks[0]["tablas"])) == ("texto 0", ["| a | b |"])


def test_title_is_the_question_cut_to_60_characters():

    long = "¿Qué resultado dio consolidar HPSS en una sola llamada por canción completa en lugar de una por segmento?"

    assert history.title_for("  ¿Qué   pasó?  ") == "¿Qué pasó?"
    assert len(history.title_for(long)) <= 60
    assert history.title_for(long).endswith("…")


def test_without_history_engine_nothing_is_read(run, monkeypatch):

    post, saved, calls = run
    
    # monkeypatch.setattr(app.state, "history", None, raising=False)
    app.state.history = None

    post({"owned": False, "history": [], "next_turno": None}, headers={"X-Client-Id": CLIENT})

    assert calls == [[("del cuerpo", "respuesta del cuerpo")]]
    assert len(saved) == 1


def test_editing_the_last_turn_reuses_its_number_and_records_what_it_replaces(run):

    post, saved, calls = run
    replaced = "c7d0e1f2-a3b4-4c5d-8e6f-7a8b9c0d1e2f"

    resp = post(
        {"owned": True, "history": [("primera", "r1")], "next_turno": 2},
        headers={"X-Client-Id": CLIENT},
        reemplaza_consulta_id=replaced,
    )
    [(row, _, _)] = saved

    assert resp.status_code == 200
    assert str(post.seen[-1]) == replaced
    assert (row["turno"], str(row["reemplaza_id"])) == (2, replaced)
    assert calls == [[("primera", "r1")]]


def test_editing_anything_but_the_last_turn_is_409(run):

    post, saved, _ = run

    resp = post(
        {"owned": True, "history": [], "next_turno": None, "conflict": True},
        headers={"X-Client-Id": CLIENT},
        reemplaza_consulta_id="c7d0e1f2-a3b4-4c5d-8e6f-7a8b9c0d1e2f",
    )

    assert resp.status_code == 409
    assert saved == []


def test_editing_without_a_stored_session_is_409(run):

    post, saved, _ = run

    no_client = post(reemplaza_consulta_id="c7d0e1f2-a3b4-4c5d-8e6f-7a8b9c0d1e2f")
    new_session = post(None, headers={"X-Client-Id": CLIENT}, reemplaza_consulta_id="c7d0e1f2-a3b4-4c5d-8e6f-7a8b9c0d1e2f")

    assert (no_client.status_code, new_session.status_code) == (409, 409)
    assert saved == []
