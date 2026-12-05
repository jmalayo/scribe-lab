import numpy as np
import pandas as pd
import pytest

from shared.router import (
    CORPUS,
    RouteClassifier,
    Router,
    courtesy_kind,
    fixed_answer,
)
from tests.unit.test_pipeline import REPO_ROOT

ROUTER_SET = REPO_ROOT / "shared/eval/router/preguntas_enrutador.csv"


def make_classifier(min_confidence=0.5, classes=("corpus", "fuera_de_alcance", "resumen_documento")):

    coef = np.eye(len(classes), 3, dtype=np.float32) * 4

    return RouteClassifier(list(classes), coef, np.zeros(len(classes)), min_confidence, "modelo-test")


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Hola", "saludo"),
        ("buenas tardes!", "saludo"),
        ("holaaa", "saludo"),
        ("hola buen día", "saludo"),
        ("gracias", "cierre"),
        ("ok gracias", "cierre"),
        ("Hasta luego, gracias", "cierre"),
        ("hola, ¿qué es HPSS?", None),
        ("buenas, ¿qué documentos tienes sobre workers?", None),
        ("gracias, ¿y qué pasa con 8 workers?", None),
        ("por favor", None),
        ("", None),
    ],
)
def test_courtesy_rule_only_matches_messages_made_of_courtesy(text, kind):

    assert courtesy_kind(text) == kind


def test_courtesy_rule_never_fires_on_other_routes_of_the_router_set():

    df = pd.read_csv(ROUTER_SET, dtype=str)
    others = df[df["ruta"] != "saludo_cortesia"]

    assert [q for q in others["pregunta"] if courtesy_kind(q)] == []


def test_fixed_answers_list_the_documents():

    documents = ["a.md", "b.md"]

    assert "`a.md`, `b.md`" in fixed_answer("saludo_cortesia", documents, "saludo")
    assert "`a.md`" in fixed_answer("meta_capacidad", documents)
    assert fixed_answer("fuera_de_alcance", documents).startswith("Solo puedo responder")
    assert fixed_answer("saludo_cortesia", documents, "cierre").startswith("¡De nada!")

    with pytest.raises(ValueError):
        fixed_answer("resumen_documento", documents)


def test_classifier_probabilities_are_a_softmax_and_round_trip(tmp_path):

    classifier = make_classifier()
    probs = classifier.probabilities([1.0, 0.0, 0.0])

    assert probs.sum() == pytest.approx(1.0)
    assert classifier.predict([1.0, 0.0, 0.0])[0] == "corpus"

    path = tmp_path / "router.npz"
    classifier.save(path)
    loaded = RouteClassifier.load(path)

    assert loaded.classes == classifier.classes
    assert loaded.embedding_model == "modelo-test"
    assert loaded.min_confidence == pytest.approx(0.5)
    assert np.allclose(loaded.probabilities([0.0, 1.0, 0.0]), probs[[1, 0, 2]])


def test_unknown_routes_are_rejected():

    with pytest.raises(ValueError):
        make_classifier(classes=("corpus", "otra"))

    with pytest.raises(ValueError):
        Router(None, ("resumen_documento",))


def test_inactive_routes_are_logged_but_answered_by_the_corpus():

    decision = Router(make_classifier()).by_vector([0.0, 0.0, 1.0])

    assert (decision.route, decision.predicted, decision.source) == (CORPUS, "resumen_documento", "clasificador")
    assert decision.confidence > 0.5


def test_an_active_route_needs_enough_confidence():

    confident = Router(make_classifier(min_confidence=0.5), ("fuera_de_alcance",)).by_vector([0.0, 1.0, 0.0])
    doubtful = Router(make_classifier(min_confidence=0.99), ("fuera_de_alcance",)).by_vector([0.0, 1.0, 0.0])

    assert confident.route == "fuera_de_alcance"
    assert (doubtful.route, doubtful.predicted) == (CORPUS, "fuera_de_alcance")


def test_without_classifier_everything_goes_to_the_corpus():

    decision = Router(None).by_vector([0.1, 0.2, 0.3])

    assert (decision.route, decision.confidence, decision.source) == (CORPUS, None, "sin_clasificador")


def test_the_shipped_model_matches_the_embedder_and_known_routes():

    classifier = RouteClassifier.load(REPO_ROOT / "app/config/router.npz")

    assert classifier.embedding_model == "paraphrase-multilingual-MiniLM-L12-v2"
    assert classifier.coef.shape == (9, 384)
    assert 0.0 <= classifier.min_confidence <= 1.0


def test_courtesy_rule_never_fires_on_realistic_corpus_questions():

    df = pd.read_csv(REPO_ROOT / "shared/eval/router/preguntas_corpus_realistas.csv", dtype=str)
    mixed = df[df["estilo"] == "mixto_saludo"]

    assert len(mixed) == 6
    assert [q for q in df["pregunta"] if courtesy_kind(q)] == []


@pytest.mark.parametrize(
    "text",
    ["¿En qué puedes ayudarme?", "Hola ¿En que puedes ayudarme?", "hola, ¿qué puedes hacer?", "¿Cómo funcionas?", "Buenas, ¿para qué sirves?", "ayuda"],
)
def test_meta_phrases_are_answered_by_rule(text):
    from shared.router import Router, is_meta

    assert is_meta(text)
    assert Router(None).by_rule(text).route == "meta_capacidad"


@pytest.mark.parametrize("text", ["¿Qué puedes hacer con HPSS?", "¿Cómo funciona el router?", "hola", "¿En qué puedes ayudarme con los workers?"])
def test_meta_rule_needs_the_whole_message(text):
    from shared.router import is_meta

    assert not is_meta(text)
