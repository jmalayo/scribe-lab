import pytest
from fastapi.testclient import TestClient

from app.api import v1
from app.main import app
from shared.suggestions import suggest

DOCS = ["music-tagger-benchmark.md", "tagger-music-genesis.md"]


def test_summary_suggestion_names_the_detected_document():
    assert suggest("corpus", "resumen_documento", 0.96, "¿De qué trata music-tagger-benchmark.md?", DOCS) == {
        "ruta": "resumen_documento", "texto": "¿Querías el resumen de `music-tagger-benchmark.md`?", "documento": "music-tagger-benchmark.md",
    }


def test_table_suggestion():
    assert suggest("corpus", "tabla_personalizada", 0.91, "Compárame los workers", DOCS)["ruta"] == "tabla_personalizada"


@pytest.mark.parametrize(
    ("route", "predicted", "confidence", "question"),
    [
        ("corpus", "resumen_documento", 0.89, "¿De qué trata genesis?"),
        ("corpus", "resumen_documento", 0.95, "¿De qué trata el documento?"),
        ("corpus", "estadistica_corpus", 0.99, "¿Cuántas veces aparece HPSS?"),
        ("saludo_cortesia", "resumen_documento", 0.99, "hola genesis"),
        ("corpus", None, None, "¿De qué trata genesis?"),
    ],
)
def test_no_suggestion(route, predicted, confidence, question):
    assert suggest(route, predicted, confidence, question, DOCS) is None


def test_accepting_a_suggestion(monkeypatch):
    calls = []
    monkeypatch.setattr(app.state, "history", "reader", raising=False)
    monkeypatch.setattr(v1, "accept_suggestion", lambda *args: calls.append(args) or bool(len(calls) == 1))
    client = TestClient(app, raise_server_exceptions=False)
    consulta = "a2b9c4d5-e6f7-4a8b-9c0d-1e2f3a4b5c6d"

    assert client.post(f"/v1/consultas/{consulta}/sugerencia/aceptar").status_code == 204
    assert client.post(f"/v1/consultas/{consulta}/sugerencia/aceptar").status_code == 404


def test_reviewed_summaries_are_served_only_when_the_file_exists(tmp_path, monkeypatch):
    from shared.settings import settings
    from shared.summaries import reviewed_summary

    folder = tmp_path / "revisados"
    folder.mkdir()
    (folder / "genesis.md").write_text("- Es histórico.\n", encoding="utf-8")
    monkeypatch.setattr(settings, "summaries_dir", str(tmp_path))
    client = TestClient(app, raise_server_exceptions=False)

    found = client.get("/v1/resumenes/genesis.md")
    missing = client.get("/v1/resumenes/benchmark.md")

    assert found.json() == {"documento": "genesis.md", "markdown": "- Es histórico."}
    assert missing.status_code == 404
    assert reviewed_summary(str(tmp_path), "../secreto.md") is None
