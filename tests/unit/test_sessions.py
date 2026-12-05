from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from app.api import sessions
from app.main import app

CLIENT = "0b7e4f2a-1c3d-4e5f-8a9b-1234567890ab"
SESSION = "6f1c2d3e-4b5a-4c6d-8e7f-9a0b1c2d3e4f"
HEADERS = {"X-Client-Id": CLIENT}
NOW = datetime(2026, 11, 5, 15, 2, 10, tzinfo=UTC)


@pytest.fixture
def api(monkeypatch):

    calls = []
    monkeypatch.setattr(app.state, "history", "reader", raising=False)

    def record(name, result):
        def fake(*args):
            calls.append((name, args))
            return result
        return fake

    def install(**results):
        for name, result in results.items():
            monkeypatch.setattr(sessions, name, record(name, result))
        return TestClient(app, raise_server_exceptions=False)

    return install, calls


def test_list_returns_the_client_sessions(api):

    install, calls = api
    client = install(list_sessions=[{"id": SESSION, "titulo": "¿Qué pasó?", "creada_en": NOW, "actualizada_en": NOW, "turnos": 2}])

    resp = client.get("/v1/sessions?limit=5&before=2026-11-05T16:00:00Z", headers=HEADERS)
    [(_, (engine, cliente, key, limit, before))] = calls

    assert resp.status_code == 200
    assert resp.json() == [
        {"id": SESSION, "titulo": "¿Qué pasó?", "creada_en": "2026-11-05T15:02:10Z", "actualizada_en": "2026-11-05T15:02:10Z", "turnos": 2}
    ]
    assert (engine, str(cliente), key, limit, before.hour) == ("reader", CLIENT, None, 5, 16)


def test_detail_returns_turns_with_their_citations(api):

    install, _ = api
    turn = {
        "consulta_id": "a2b9c4d5-e6f7-4a8b-9c0d-1e2f3a4b5c6d",
        "turno": 1,
        "pregunta": "¿Qué pasó?",
        "respuesta": "respuesta",
        "abstencion": False,
        "citas": [{"chunk_id": "c0", "doc_id": "doc.md", "score": 0.9, "texto": "texto 0", "tablas": ["| a |"]}],
        "creada_en": NOW,
    }
    client = install(get_session={"id": SESSION, "titulo": "¿Qué pasó?", "turnos": [turn]})

    body = client.get(f"/v1/sessions/{SESSION}", headers=HEADERS).json()

    assert body["turnos"][0]["citas"][0] == {"chunk_id": "c0", "doc_id": "doc.md", "score": 0.9, "texto": "texto 0", "tablas": ["| a |"]}


@pytest.mark.parametrize(
    ("method", "path", "body", "fake"),
    [
        ("get", f"/v1/sessions/{SESSION}", None, {"get_session": None}),
        ("patch", f"/v1/sessions/{SESSION}", {"titulo": "nuevo"}, {"update_session": False}),
        ("delete", f"/v1/sessions/{SESSION}", None, {"update_session": False}),
    ],
)
def test_a_missing_or_foreign_session_is_404(api, method, path, body, fake):

    install, _ = api
    client = install(**fake)

    resp = client.request(method, path, json=body, headers=HEADERS)

    assert (resp.status_code, resp.json()["detail"]) == (404, "No existe la sesión.")


def test_rename_trims_the_title_and_delete_marks_the_time(api):

    install, calls = api
    client = install(update_session=True)

    rename = client.patch(f"/v1/sessions/{SESSION}", json={"titulo": "  Costos de HPSS  "}, headers=HEADERS)
    delete = client.delete(f"/v1/sessions/{SESSION}", headers=HEADERS)
    [(_, rename_args), (_, delete_args)] = calls

    assert (rename.status_code, delete.status_code) == (204, 204)
    assert rename_args[-1] == {"titulo": "Costos de HPSS"}
    assert set(delete_args[-1]) == {"borrada_en"}


@pytest.mark.parametrize("titulo", ["", "x" * 81])
def test_an_empty_or_long_title_is_a_validation_error(api, titulo):

    install, calls = api
    client = install(update_session=True)

    assert client.patch(f"/v1/sessions/{SESSION}", json={"titulo": titulo}, headers=HEADERS).status_code == 422
    assert calls == []


def test_the_client_id_header_is_required(api):

    install, _ = api

    assert install(list_sessions=[]).get("/v1/sessions").status_code == 422


def test_without_history_engine_sessions_are_503(api, monkeypatch):

    install, _ = api
    client = install(list_sessions=[])

    # monkeypatch.setattr(app.state, "history", None, raising=False)
    app.state.history = None

    resp = client.get("/v1/sessions", headers=HEADERS)

    assert resp.status_code == 503
    assert resp.json()["detail"] == "El historial no está disponible en este despliegue."
