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
    client = install(add_to_folder=True, remove_from_folder=False, get_user_document=None)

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


OWN_ROW = {
    "id": FOLDER,
    "doc_id": f"propio/{FOLDER}/mio.md",
    "nombre": "mio.md",
    "markdown": "# Mío\n\nPárrafo propio sobre HPSS.",
    "palabras": 5,
    "creada_en": NOW,
}


class FakeIndex:

    def __init__(self, fail=False):
        self.fail = fail
        self.added, self.deleted = [], []

    def add(self, owner, doc_id, markdown, size, overlap, config):
        if self.fail:
            raise RuntimeError("tei caído")
        self.added.append((owner, doc_id, config["embedding_model"]))
        return 1

    def delete(self, owner, doc_id):
        self.deleted.append((owner, doc_id))

    def chunks(self, owner):
        return [{"chunk_id": "p1", "doc_id": OWN_ROW["doc_id"], "chunk_index": 0, "text": "Párrafo propio sobre HPSS.", "tables": []}]


@pytest.fixture
def own(api, monkeypatch):

    from app.deps import get_pipeline
    from tests.unit.test_pipeline import make_pipeline

    install, calls = api
    pipeline = make_pipeline()
    pipeline.user_index = FakeIndex()
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    monkeypatch.setattr(app.state, "pipeline", pipeline, raising=False)
    monkeypatch.setattr(explore, "retrieval_rows", lambda engine, days: [])

    return install, calls, pipeline.user_index


def test_upload_validates_then_stores_and_indexes_under_the_owner(own):

    install, calls, index = own
    client = install(create_user_document=OWN_ROW)
    body = {"nombre": "mio.md", "markdown": "# Mío\r\n\r\nPárrafo propio sobre HPSS."}

    created = client.post("/v1/documentos", json=body, headers=HEADERS)

    assert created.status_code == 201
    assert (created.json()["nombre"], created.json()["propio"], created.json()["fragmentos"]) == ("mio.md", True, 1)
    assert calls[0][1][3]["markdown"] == "# Mío\n\nPárrafo propio sobre HPSS."
    assert index.added == [(f"{CLIENT}:-", OWN_ROW["doc_id"], "paraphrase-multilingual-MiniLM-L12-v2")]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"nombre": "mal nombre.md", "markdown": "x"}, 422),
        ({"nombre": "doc.txt", "markdown": "x"}, 422),
        ({"nombre": "vacio.md", "markdown": " ¡¡ "}, 422),
        ({"nombre": "a.md", "markdown": "texto"}, 409),
        ({"nombre": "grande.md", "markdown": "a" * (2 * 1024 * 1024 + 1)}, 413),
    ],
)
def test_upload_rejects_bad_names_empty_or_large_files_and_corpus_names(own, body, status):

    install, _, index = own

    assert install().post("/v1/documentos", json=body, headers=HEADERS).status_code == status
    assert index.added == []


def test_a_failed_index_removes_the_stored_document(own):

    install, calls, _ = own
    failing = FakeIndex(fail=True)
    app.state.pipeline.user_index = failing
    client = install(create_user_document=OWN_ROW, delete_user_document=True)

    resp = client.post("/v1/documentos", json={"nombre": "mio.md", "markdown": "texto propio"}, headers=HEADERS)

    assert resp.status_code == 503
    assert failing.deleted == [(f"{CLIENT}:-", OWN_ROW["doc_id"])]
    assert calls[-1][0] == "delete_user_document"


def test_own_documents_are_listed_read_and_deleted_but_corpus_ones_are_not_deleted(own):

    install, _, index = own
    client = install(list_user_documents=[OWN_ROW], get_user_document=OWN_ROW, delete_user_document=True, list_user_summaries=[])

    listed = client.get("/v1/documentos", headers=HEADERS).json()
    detail = client.get("/v1/documentos/mio.md", headers=HEADERS).json()
    fragments = client.get("/v1/documentos/mio.md/fragmentos", headers=HEADERS).json()
    summaries = client.get("/v1/documentos/mio.md/resumenes", headers=HEADERS).json()

    assert "mio.md" in [d["nombre"] for d in listed]
    assert (detail["propio"], detail["markdown"]) == (True, OWN_ROW["markdown"])
    assert [f["chunk_id"] for f in fragments] == ["p1"]
    assert summaries == []
    assert client.delete("/v1/documentos/a.md", headers=HEADERS).status_code == 403
    assert client.delete("/v1/documentos/mio.md", headers=HEADERS).status_code == 204
    assert index.deleted == [(f"{CLIENT}:-", OWN_ROW["doc_id"])]


def test_without_a_client_own_documents_stay_hidden(own):

    install, calls, _ = own
    client = install(list_user_documents=[OWN_ROW], get_user_document=OWN_ROW)

    assert "mio.md" not in [d["nombre"] for d in client.get("/v1/documentos").json()]
    assert client.get("/v1/documentos/mio.md").status_code == 404
    assert not [c for c in calls if c[0] in ("list_user_documents", "get_user_document")]


def test_user_summaries_are_created_edited_and_deleted(own):

    install, calls, _ = own
    summary = {"id": FOLDER, "titulo": "Mío", "markdown": "- uno", "propio": True}
    client = install(create_user_summary=summary, update_user_summary=None, delete_user_summary=True)

    created = client.post("/v1/documentos/a.md/resumenes", json={"titulo": " Mío ", "markdown": " - uno "}, headers=HEADERS)

    assert created.status_code == 201
    assert calls[0][1][-1] == {"doc_id": "lib/a.md", "titulo": "Mío", "markdown": "- uno"}
    assert client.patch(f"/v1/resumenes/{FOLDER}", json={"titulo": "Otro"}, headers=HEADERS).status_code == 404
    assert client.patch(f"/v1/resumenes/{FOLDER}", json={}, headers=HEADERS).status_code == 422
    assert client.delete(f"/v1/resumenes/{FOLDER}", headers=HEADERS).status_code == 204
