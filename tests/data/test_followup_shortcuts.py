import pandas as pd

from shared.eval.data import load_questions
from shared.followups import match_shortcut, summary_request


def content_test_questions() -> list[str]:

    router = pd.read_csv("shared/eval/router/preguntas_enrutador.csv", dtype=str)
    realistic = pd.read_csv("shared/eval/router/preguntas_corpus_realistas.csv", dtype=str)
    split = pd.read_csv("shared/eval/router/division_135_por_grupo.csv", dtype=str).set_index("id")["split"]
    real = [q["question"] for q in load_questions() if split.get(q["id"]) == "test"]

    return [
        *realistic[realistic["split_sugerido"] == "test"]["pregunta"],
        *router[(router["ruta"] == "corpus") & (router["split"] == "test")]["pregunta"],
        *real,
    ]


def test_no_content_question_is_taken_by_a_text_shortcut():

    questions = content_test_questions()
    caught = [q for q in questions if match_shortcut(q)]

    assert len(questions) == 130
    assert caught == []


def test_no_content_question_triggers_the_summary_route():

    documents = sorted(p.name for p in __import__("pathlib").Path("corpus_demo/music-tagger").glob("*.md"))
    caught = [q for q in content_test_questions() if summary_request(q, documents)]

    assert caught == []


def test_meta_rule_catches_meta_questions_but_no_content_question():

    from shared.router import is_meta

    router = pd.read_csv("shared/eval/router/preguntas_enrutador.csv", dtype=str)
    meta = router[router["ruta"] == "meta_capacidad"]["pregunta"].tolist()
    caught = [q for q in meta if is_meta(q)]

    assert [q for q in content_test_questions() if is_meta(q)] == []
    assert len(caught) == 9


def test_no_content_question_triggers_the_count_rule_and_the_examples_do():

    from shared.followups import count_request

    documents = sorted(p.name for p in __import__("pathlib").Path("corpus_demo/music-tagger").glob("*.md"))

    assert [q for q in content_test_questions() if count_request(q, documents)] == []
    assert count_request("¿Cuántas veces aparece HPSS?", documents).termino == "HPSS"
    assert summary_request("Resumen de tagger-music-genesis.md", documents) == "tagger-music-genesis.md"
