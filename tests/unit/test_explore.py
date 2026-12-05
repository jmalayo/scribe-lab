import uuid

import pytest
from fastapi.testclient import TestClient

from app.api import explore
from app.main import app
from shared.explore import Catalog, first_paragraph, shorten

LONG = "texto suficientemente largo para contar como fragmento útil del documento"
CLIENT = "0b7e4f2a-1c3d-4e5f-8a9b-1234567890ab"
QUESTION = "6f1c2d3e-4b5a-4c6d-8e7f-9a0b1c2d3e4f"


def chunk(chunk_id, index, text, doc_id="lib/a.md", tables=None):

    return {"chunk_id": chunk_id, "chunk_index": index, "doc_id": doc_id, "text": text, "tables": tables or []}


CHUNKS = [
    chunk("a1", 1, f"HPSS es lento y `perc_ratio` pesa. {LONG}", tables=[{"text_content": "| a | b |\n|---|---|\n| 1 | 2 |"}]),
    chunk("a0", 0, f"Introducción sobre HPSS y Random Forest. {LONG}"),
    chunk("b0", 0, f"Los workers descargan con `yt-dlp`. {LONG}", "lib/b.md"),
]


@pytest.fixture
def catalog(tmp_path):

    corpus = tmp_path / "corpus" / "lib"
    corpus.mkdir(parents=True)
    (corpus / "a.md").write_text("# A\n\nPrimer párrafo del documento A.\n\nOtro.", encoding="utf-8")
    (corpus / "b.md").write_text("# B\n\nTexto de B.", encoding="utf-8")
    reviewed = tmp_path / "resumenes" / "revisados"
    (reviewed / "a").mkdir(parents=True)
    (reviewed / "a.md").write_text("- Es la fuente **vigente**.\n- Otra idea.", encoding="utf-8")
    (reviewed / "a" / "ejecutivo.md").write_text("# Resumen ejecutivo\n\n- Corto.", encoding="utf-8")

    return Catalog(CHUNKS, str(tmp_path / "corpus"), str(tmp_path / "resumenes"))


def test_fragments_follow_the_document_order_with_tables_and_counts(catalog):

    fragments = catalog.fragments("lib/a.md", {"a1": 3})

    assert [(f["chunk_id"], f["n"], f["recuperaciones"]) for f in fragments] == [("a0", 1, 0), ("a1", 2, 3)]
    assert fragments[1]["tablas"] == ["| a | b |\n|---|---|\n| 1 | 2 |"]


def test_documents_are_sorted_by_retrievals_and_described_by_their_summary(catalog):

    docs = catalog.documents({"b0": 2, "a1": 1})

    assert [d["nombre"] for d in docs] == ["b.md", "a.md"]
    a = docs[1]
    assert (a["descripcion"], a["fragmentos"], a["fragmentos_usados"], a["recuperaciones"]) == ("Es la fuente vigente.", 2, 1, 1)
    assert "HPSS" in a["temas"]
    assert docs[0]["descripcion"] == "Texto de B."


def test_summaries_list_the_general_one_first_then_the_extra_files(catalog):

    assert [(s["id"], s["titulo"]) for s in catalog.summaries("lib/a.md")] == [("general", "Resumen general"), ("ejecutivo", "Resumen ejecutivo")]
    assert catalog.summaries("lib/b.md") == []


def test_markdown_never_leaves_the_corpus_folder(catalog):

    assert catalog.markdown("lib/a.md").startswith("# A")
    assert catalog.markdown("../resumenes/revisados/a.md") is None


def test_topics_mix_searched_terms_own_terms_and_corpus_terms(catalog):

    rows = [{"pregunta": "¿Por qué HPSS es lento?", "chunk_id": "a1"}]
    vocabulary = [
        {"termino": "Mi término", "clave": "mi termino", "concepto": "Algo propio", "accion": "agregado"},
        {"termino": "perc_ratio", "clave": "perc ratio", "concepto": None, "accion": "oculto"},
    ]

    topics = catalog.topics(rows, vocabulary, 4, [{"chunk_id": "p1", "doc_id": "propio/1/mio.md", "text": "Hablo de mi término acá."}])

    assert [(t["termino"], t["origen"], t["menciones"]) for t in topics[:2]] == [("Mi término", "propio", 0), ("HPSS", "busquedas", 1)]
    assert topics[0]["concepto"] == "Algo propio"
    assert topics[0]["documentos"] == ["propio/1/mio.md"]
    assert "perc_ratio" not in [t["termino"] for t in topics]
    assert len(topics) == 4


def test_helpers_describe_and_shorten():

    assert first_paragraph("---\na: 1\n---\n# T\n\n| x |\n\nHola **mundo**.") == "Hola mundo."
    assert shorten("uno dos tres cuatro", 9) == "uno dos…"


@pytest.fixture
def api(catalog, monkeypatch):

    app.dependency_overrides[explore.catalog] = lambda: catalog
    app.dependency_overrides[explore.explore_engine] = lambda: "engine"
    calls = []
    monkeypatch.setattr(explore, "retrieval_rows", lambda engine, days: calls.append(("rows", days)) or [{"pregunta": "¿HPSS?", "chunk_id": "a1"}])
    monkeypatch.setattr(explore, "list_vocabulary", lambda engine, cliente, key: calls.append(("vocabulario", str(cliente))) or [])
    monkeypatch.setattr(
        explore,
        "list_user_summaries",
        lambda engine, cliente, key, doc_id: [{"id": "u1", "titulo": "Mío", "markdown": "- mío", "propio": True}],
    )

    yield TestClient(app, raise_server_exceptions=False), calls
    app.dependency_overrides.clear()


def test_api_lists_documents_and_returns_one_with_its_markdown(api):

    client, calls = api

    listed = client.get("/v1/documentos").json()
    detail = client.get("/v1/documentos/a.md").json()

    assert [d["nombre"] for d in listed] == ["a.md", "b.md"]
    assert detail["markdown"].startswith("# A") and detail["recuperaciones"] == 1
    assert ("rows", 30) in calls
    assert client.get("/v1/documentos/nada.md").status_code == 404


def test_api_returns_fragments_and_adds_own_summaries_only_with_a_client(api):

    client, _ = api

    fragments = client.get("/v1/documentos/a.md/fragmentos").json()
    anonymous = client.get("/v1/documentos/a.md/resumenes").json()
    own = client.get("/v1/documentos/a.md/resumenes", headers={"X-Client-Id": CLIENT}).json()

    assert [f["n"] for f in fragments] == [1, 2] and fragments[1]["recuperaciones"] == 1
    assert [s["id"] for s in anonymous] == ["general", "ejecutivo"]
    assert [s["id"] for s in own] == ["general", "ejecutivo", "u1"]


def test_api_topics_read_the_client_vocabulary(api):

    client, calls = api

    topics = client.get("/v1/temas?limite=3", headers={"X-Client-Id": CLIENT}).json()

    assert topics[0] == {"termino": "HPSS", "clave": "hpss", "menciones": 1, "documentos": ["lib/a.md"], "origen": "busquedas", "concepto": None}
    assert len(topics) == 3
    assert ("vocabulario", CLIENT) in calls
    assert client.get("/v1/temas?limite=0").status_code == 422


def test_key_question_endpoints_show_the_window_and_one_question(api, monkeypatch):

    from app.deps import get_pipeline
    from tests.unit.test_pipeline import make_pipeline

    client, _ = api
    row = {"id": uuid.UUID(QUESTION), "semilla_chunk_id": "a1", "estado": "activa", "recuperaciones": 4, "posicion": 1, "texto": "¿Por qué HPSS es lento?", "chunks": [{"chunk_id": "a1", "doc_id": "lib/a.md"}]}

    class Service:
        def check(self, pipeline, catalog, engine):
            return True

        def active(self, engine):
            return [row]

    app.dependency_overrides[explore.key_questions] = lambda: Service()
    app.dependency_overrides[get_pipeline] = make_pipeline

    window = client.get("/v1/preguntas-clave").json()
    detail = client.get(f"/v1/preguntas-clave/{QUESTION}").json()

    assert window["actualizando"] is True
    assert window["preguntas"][0]["fragmentos"] == [{"chunk_id": "a1", "doc_id": "lib/a.md", "n": 2, "texto": None, "tablas": None, "recuperaciones": None}]
    assert detail["fragmentos"][0]["recuperaciones"] == 1 and detail["fragmentos"][0]["tablas"] == ["| a | b |\n|---|---|\n| 1 | 2 |"]
    assert client.get("/v1/preguntas-clave/6f1c2d3e-4b5a-4c6d-8e7f-000000000000").status_code == 404


def test_preview_cuts_at_a_paragraph_and_points_take_the_first_bullets():

    from shared.explore import points, preview

    text = "---\n" + "\n\n".join(f"Párrafo {i} " + "x" * 60 for i in range(60))

    assert len(preview(text)) <= 2200 and preview(text).endswith("x") and not preview(text).startswith("---")
    assert points("- uno\n- **dos**\n- tres\n- cuatro") == ["uno", "dos", "tres"]
    assert points("Solo un párrafo.") == ["Solo un párrafo."]


def test_api_lists_every_summary_with_its_document_and_points(api, monkeypatch):

    client, _ = api
    monkeypatch.setattr(explore, "list_all_user_summaries", lambda engine, cliente, key: [{"id": "u1", "doc_id": "lib/b.md", "titulo": "Mío", "markdown": "- mío", "propio": True}])
    monkeypatch.setattr(explore, "list_user_documents", lambda engine, cliente, key: [])

    listed = client.get("/v1/resumenes", headers={"X-Client-Id": CLIENT}).json()
    docs = client.get("/v1/documentos").json()

    assert [(s["id"], s["doc_id"], s["puntos"]) for s in listed] == [
        ("u1", "lib/b.md", ["mío"]),
        ("general", "lib/a.md", ["Es la fuente vigente.", "Otra idea."]),
        ("ejecutivo", "lib/a.md", ["Corto."]),
    ]
    assert docs[0]["vista_previa"].startswith("# A")
