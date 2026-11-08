import uuid
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from app.api import explore
from app.main import app
from shared.db import AlreadyExists, LimitReached
from tests.unit.test_explore import CHUNKS

CLIENT = "0b7e4f2a-1c3d-4e5f-8a9b-1234567890ab"
HEADERS = {"X-Client-Id": CLIENT}
FOLDER = "6f1c2d3e-4b5a-4c6d-8e7f-9a0b1c2d3e4f"
NOW = datetime(2026, 11, 8, 12, 0, tzinfo=UTC)


@pytest.fixture
def api(tmp_path, monkeypatch):

    from shared.explore import Catalog

    calls = []
    app.dependency_overrides[explore.catalog] = lambda: Catalog(CHUNKS, str(tmp_path), str(tmp_path))
    app.dependency_overrides[explore.explore_engine] = lambda: "engine"

    def install(**results):
        for name, result in results.items():
            def fake(*args, _name=name, _result=result):
                calls.append((_name, args))
                if isinstance(_result, Exception):
                    raise _result
                return _result
            monkeypatch.setattr(explore, name, fake)
        return TestClient(app, raise_server_exceptions=False)

    yield install, calls
    app.dependency_overrides.clear()


def folder(**extra):

    return {"id": FOLDER, "nombre": "Finanzas", "documentos": [], "creada_en": NOW, "actualizada_en": NOW} | extra


def test_writes_need_a_client_and_a_database(api):

    install, _ = api
    client = install()

    assert client.get("/v1/carpetas").status_code == 422
    app.dependency_overrides[explore.explore_engine] = lambda: None
    assert client.get("/v1/carpetas", headers=HEADERS).status_code == 503


def test_create_list_rename_and_delete_folders(api):

    install, calls = api
    client = install(create_folder=folder(), list_folders=[folder(documentos=["lib/a.md"])], rename_folder=True, delete_folder=False)

    created = client.post("/v1/carpetas", json={"nombre": "  Finanzas "}, headers=HEADERS)
    listed = client.get("/v1/carpetas", headers=HEADERS).json()

    assert created.status_code == 201
    assert calls[0][1][1:] == (uuid.UUID(CLIENT), None, "Finanzas")
    assert listed[0]["documentos"] == ["lib/a.md"]
    assert client.patch(f"/v1/carpetas/{FOLDER}", json={"nombre": "Otra"}, headers=HEADERS).status_code == 204
    assert client.delete(f"/v1/carpetas/{FOLDER}", headers=HEADERS).status_code == 404
    assert client.post("/v1/carpetas", json={"nombre": ""}, headers=HEADERS).status_code == 422


@pytest.mark.parametrize("error", [AlreadyExists("Ya existe una carpeta con ese nombre."), LimitReached("límite")])
def test_folder_conflicts_are_409(api, error):

    install, _ = api
    client = install(create_folder=error)

    resp = client.post("/v1/carpetas", json={"nombre": "Finanzas"}, headers=HEADERS)

    assert (resp.status_code, resp.json()["detail"]) == (409, str(error))


def test_folder_documents_must_exist_in_the_catalog(api):

    install, calls = api
    client = install(add_to_folder=True, remove_from_folder=False)

    assert client.put(f"/v1/carpetas/{FOLDER}/documentos/a.md", headers=HEADERS).status_code == 204
    assert calls[-1][1][-1] == "lib/a.md"
    assert client.put(f"/v1/carpetas/{FOLDER}/documentos/nada.md", headers=HEADERS).status_code == 404
    assert client.delete(f"/v1/carpetas/{FOLDER}/documentos/a.md", headers=HEADERS).status_code == 404


def test_vocabulary_terms_get_a_key_and_a_trimmed_concept(api):

    install, calls = api
    term = {"id": FOLDER, "termino": "Random Forests", "clave": "random forest", "concepto": "Bosque", "accion": "agregado"}
    client = install(create_term=term, update_term=term, delete_term=True, list_vocabulary=[term])

    created = client.post("/v1/vocabulario", json={"termino": " Random Forests ", "concepto": "  Bosque "}, headers=HEADERS)
    client.patch(f"/v1/vocabulario/{FOLDER}", json={"concepto": None}, headers=HEADERS)

    assert created.status_code == 201
    assert calls[0][1][-1] == {"termino": "Random Forests", "clave": "random forest", "concepto": "Bosque", "accion": "agregado"}
    assert calls[1][1][-1] == {"concepto": None}
    assert client.patch(f"/v1/vocabulario/{FOLDER}", json={}, headers=HEADERS).status_code == 422
    assert client.post("/v1/vocabulario", json={"termino": "¡¡"}, headers=HEADERS).status_code == 422
    assert client.delete(f"/v1/vocabulario/{FOLDER}", headers=HEADERS).status_code == 204
    assert client.get("/v1/vocabulario", headers=HEADERS).json() == [term]
