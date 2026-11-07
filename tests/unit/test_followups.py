from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from app import followups as app_followups
from app.api import sessions
from app.main import app
from shared import followups

CLIENT = "0b7e4f2a-1c3d-4e5f-8a9b-1234567890ab"
SESSION = "6f1c2d3e-4b5a-4c6d-8e7f-9a0b1c2d3e4f"
TURN = "a2b9c4d5-e6f7-4a8b-9c0d-1e2f3a4b5c6d"
HEADERS = {"X-Client-Id": CLIENT}
NOW = datetime(2026, 11, 6, 15, 0, tzinfo=UTC)
TABLE = "| Workers | Total (s) | Por canción (s) |\n| --- | --- | --- |\n| 16    | 103.48 | 3.70 |\n| 1 | 379.62 | 13.56 |"
RECORD = {
    "id": "bench#1", "tipo": "tabla", "documento": "bench.md", "seccion": "Benchmark",
    "encabezados": ["Workers", "Total (s)", "Por canción (s)"],
    "filas": [["16", "103.48", "3.70"], ["1", "379.62", "13.56"]],
    "lineas": ["| 16    | 103.48 | 3.70 |", "| 1 | 379.62 | 13.56 |"],
}
CITATION = {"chunk_id": "c0", "doc_id": "lib/bench.md", "score": 0.9, "texto": "Tiempos [[TABLE:0]]", "tablas": [TABLE]}


def turn(n, question, answer, citations=(), route=None):
    return {"consulta_id": f"a2b9c4d5-e6f7-4a8b-9c0d-1e2f3a4b5c6{n}", "turno": n, "pregunta": question, "respuesta": answer,
            "abstencion": False, "citas": list(citations), "creada_en": NOW, "ruta": route}


@pytest.mark.parametrize(
    ("text", "name"),
    [("¿Dónde nos quedamos?", "estado"), ("Ver como tabla", "tabla"), ("  mostrar FUENTE literal ", "fuente"), ("Ponlo en una tabla.", "tabla")],
)
def test_shortcuts_match_whole_messages(text, name):
    assert followups.match_shortcut(text) == name


@pytest.mark.parametrize("text", ["Ponlo en una tabla con los workers", "¿Dónde nos quedamos con HPSS?", "ver como tabla los kernels", "fuente"])
def test_shortcuts_do_not_match_longer_or_partial_messages(text):
    assert followups.match_shortcut(text) is None


def test_sources_are_returned_literally_without_table_markers():
    text, found = followups.sources_markdown([CITATION])

    assert found
    assert "**1. `bench.md`**" in text
    assert "[[TABLE" not in text
    assert "| 16    | 103.48 | 3.70 |" in text


def test_table_is_built_from_the_record_found_in_the_sources():
    text, found = followups.table_markdown([CITATION], [RECORD])

    assert found
    assert "Tabla de `bench.md`, sección «Benchmark»" in text
    assert "| 16 | 103.48 | 3.70 |" in text


def test_table_says_so_when_the_sources_have_no_table():
    text, found = followups.table_markdown([{**CITATION, "tablas": []}], [RECORD])

    assert (text, found) == (followups.NO_TABLE, False)


def test_state_lists_the_last_answered_turns():
    turns = [turn(i, f"pregunta {i}", f"respuesta {i}") for i in range(1, 8)]
    text, found = followups.state_markdown(turns)

    assert found
    assert "pregunta 3" in text and "pregunta 7" in text and "pregunta 2" not in text


def test_followups_skip_previous_shortcut_turns():
    turns = [turn(1, "¿Tiempos?", "respuesta", [CITATION]), turn(2, "Mostrar fuente literal", "Fragmentos…", route="atajo_fuente")]

    assert followups.answer("tabla", turns, [RECORD])[1] is True


def test_no_previous_answer():
    assert followups.answer("fuente", [], [RECORD]) == (followups.NO_PREVIOUS, False)


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(app.state, "history", "reader", raising=False)
    monkeypatch.setattr(sessions, "records", lambda _: [RECORD])

    def install(turns):
        detail = {"id": SESSION, "titulo": "t", "turnos": turns}
        monkeypatch.setattr(sessions, "get_session", lambda *args: detail)
        monkeypatch.setattr(app_followups, "get_session", lambda *args: detail)
        monkeypatch.setattr(app_followups, "records", lambda _: [RECORD])
        return TestClient(app, raise_server_exceptions=False)

    return install


class StubPipeline:
    config = type("C", (), {"corpus_dir": "corpus_demo", "pipeline_version": "t", "prompt_version": "v1"})()
    llm = type("L", (), {"provider": "none", "model": "none"})()
    score_key = "score"
    embedder = None

    def documents(self):
        return ["music-tagger-benchmark.md", "tagger-music-genesis.md", "PLAN-fewshot-mert-prototipos.md", "fewshot-resultados.md", "async-music-fetch-engine-README.md"]

    def run(self, *args, **kwargs):
        raise AssertionError("no debía llamar al pipeline")


def test_buttons_return_source_table_and_state(api):
    from app.deps import get_pipeline

    client = api([turn(1, "¿Tiempos?", "respuesta", [CITATION])])
    base = f"/v1/sessions/{SESSION}"
    consulta = "a2b9c4d5-e6f7-4a8b-9c0d-1e2f3a4b5c61"
    app.dependency_overrides[get_pipeline] = StubPipeline

    try:
        source = client.get(f"{base}/consultas/{consulta}/fuente", headers=HEADERS).json()
        table = client.get(f"{base}/consultas/{consulta}/tabla", headers=HEADERS).json()
        state = client.get(f"{base}/donde-quedamos", headers=HEADERS).json()
    finally:
        app.dependency_overrides.clear()

    assert (source["tipo"], source["encontrado"]) == ("fuente", True)
    assert table["encontrado"] and "103.48" in table["markdown"]
    assert state["encontrado"] and "¿Tiempos?" in state["markdown"]


def test_button_for_a_turn_outside_the_session_is_404(api):
    client = api([turn(1, "¿Tiempos?", "respuesta", [CITATION])])

    assert client.get(f"/v1/sessions/{SESSION}/consultas/{TURN}/fuente", headers=HEADERS).status_code == 404


def test_text_shortcut_answers_without_running_the_pipeline(api):
    from app.deps import get_pipeline

    client = api([turn(1, "¿Tiempos?", "respuesta", [CITATION])])
    app.dependency_overrides[get_pipeline] = StubPipeline

    try:
        body = client.post("/v1/query", json={"question": "Ver como tabla", "session_id": SESSION}, headers=HEADERS).json()
    finally:
        app.dependency_overrides.clear()

    assert body["route"] == "atajo_tabla"
    assert "103.48" in body["answer"]


SUMMARY_QUESTIONS = {
    "music-tagger-benchmark.md": "¿De qué trata music-tagger-benchmark.md?",
    "tagger-music-genesis.md": "Resumen de genesis",
    "PLAN-fewshot-mert-prototipos.md": "Dame un resumen del plan few-shot",
    "fewshot-resultados.md": "¿Cuáles son los puntos importantes de fewshot-resultados.md?",
    "async-music-fetch-engine-README.md": "Resume el documento async-music-fetch-engine-README.md",
}


@pytest.mark.parametrize(("document", "question"), SUMMARY_QUESTIONS.items())
def test_each_document_returns_exactly_its_reviewed_file(document, question):
    from pathlib import Path

    from app.deps import get_pipeline
    from shared.summaries import render

    client = TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides[get_pipeline] = StubPipeline

    try:
        body = client.post("/v1/query", json={"question": question}).json()
    finally:
        app.dependency_overrides.clear()

    expected = Path("resumenes/revisados", document).read_text(encoding="utf-8").strip()

    assert body["route"] == "resumen_documento"
    assert body["answer"] == render(document, expected)
    assert body["citations"] == []


@pytest.mark.parametrize(
    ("headers", "expected"),
    [({"X-Client-Id": CLIENT}, "usuario"), ({}, "test"), ({"X-Client-Id": CLIENT, "X-Origen": "test"}, "test"), ({"X-Origen": "Usuario"}, "usuario")],
)
def test_origin_comes_from_the_header_or_the_client_id(headers, expected):
    from starlette.requests import Request

    from app.query_log import origin

    scope = {"type": "http", "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]}

    assert origin(Request(scope)) == expected


class TopicEmbedder:
    @staticmethod
    def vector(text):
        import numpy as np
        return np.array([1.0, 0.0]) if "orker" in text else np.array([0.0, 1.0])

    def encode(self, texts, normalize_embeddings=False):
        import numpy as np
        return self.vector(texts) if isinstance(texts, str) else np.array([self.vector(x) for x in texts])


OTHER = {**RECORD, "id": "bench#2", "seccion": "Silhouette", "encabezados": ["Categoría", "Silhouette"], "filas": [["alta", "0.07"]], "lineas": ["| alta | 0.07 |"]}
BOTH = {**CITATION, "tablas": [TABLE, "| Categoría | Silhouette |\n| --- | --- |\n| alta | 0.07 |"]}


def test_table_button_lists_the_source_tables_ordered_by_the_turn_question():
    text, found = followups.table_markdown([BOTH], [OTHER, RECORD], "Compárame los workers por canción", TopicEmbedder())

    assert found
    assert text.startswith("Las fuentes tienen varias tablas parecidas")
    assert text.index("«Benchmark»") < text.index("«Silhouette»")


def test_table_button_builds_the_only_source_table_directly():
    text, _ = followups.table_markdown([CITATION], [OTHER, RECORD], "Compárame los workers", TopicEmbedder())

    assert text.startswith("Tabla de `bench.md`, sección «Benchmark»")


def test_deep_search_answers_503_while_the_reranker_is_down(monkeypatch):
    from app import deep_search
    from app.deps import get_pipeline

    monkeypatch.setattr(deep_search.settings, "reranker_mode", "server")
    monkeypatch.setattr(deep_search, "reranker_ready", lambda: False)
    client = TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides[get_pipeline] = StubPipeline

    try:
        resp = client.post("/v1/query", json={"question": "¿Qué es HPSS?", "a_fondo": True})
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 503
    assert resp.json()["detail"] == deep_search.UNAVAILABLE


def test_deep_search_uses_k20_and_the_reranker(monkeypatch):
    from app import deep_search
    from tests.unit.test_pipeline import FakeLLM, make_pipeline

    monkeypatch.setattr(deep_search.settings, "reranker_mode", "server")
    monkeypatch.setattr(deep_search, "reranker_ready", lambda: True)
    deep = deep_search.deep_pipeline(make_pipeline(llm=FakeLLM()))

    assert (deep.config.reranker, deep.config.top_k, deep.config.pool_size, deep.router) == (True, 20, 40, None)
