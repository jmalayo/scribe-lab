import pytest

from shared.eval.grounding import GroundingResult
from shared.pipeline import QueryCancelled
from tests.unit.test_memory import memory_pipeline
from tests.unit.test_pipeline import FakeLLM, make_config, make_pipeline


def collect():

    steps = []

    def on_step(step, status, data):
        steps.append((step, status, data))

    return steps, on_step


def test_a_plain_query_reports_search_skipped_rerank_and_llm():

    steps, on_step = collect()
    pipeline = make_pipeline()
    result = pipeline.run("¿qué pasó?", on_step=on_step)

    assert [(s, st) for s, st, _ in steps] == [
        ("busqueda", "en_curso"),
        ("busqueda", "hecho"),
        ("reranking", "omitido"),
        ("llm", "en_curso"),
        ("llm", "hecho"),
    ]
    search = steps[1][2]
    assert [c["chunk_id"] for c in search["chunks"]] == [c["chunk_id"] for c in result.chunks]
    assert search["score_key"] == pipeline.score_key
    assert steps[3][2] == {"fragmentos": 3, "proveedor": "fake", "modelo": "fake-model"}
    assert (steps[4][2]["tokens_entrada"], steps[4][2]["tokens_salida"]) == (11, 3)


def test_history_adds_the_rewrite_step_with_the_rewritten_question():

    steps, on_step = collect()
    result = memory_pipeline().run("¿y eso?", history=[("¿qué es HPSS?", "separa armónico y percusivo")], on_step=on_step)

    assert [(s, st) for s, st, _ in steps][:3] == [("reescritura", "en_curso"), ("reescritura", "hecho"), ("busqueda", "en_curso")]
    assert steps[1][2]["pregunta"] == result.rewritten_question


def test_abstention_and_grounding_report_their_own_steps():

    steps, on_step = collect()
    make_pipeline(config=make_config(abstention={"enabled": True, "min_score": 0.95})).run("q", on_step=on_step)

    assert ("abstencion", "hecho", {"abstiene": True}) in steps
    assert "llm" not in {s for s, _, _ in steps}

    steps, on_step = collect()
    grounder = lambda question, answer, chunks: GroundingResult(score=0.5, unsupported_sentences=[])  # noqa: E731
    make_pipeline(config=make_config(grounding={"enabled": True}), grounder=grounder).run("q", on_step=on_step)

    assert [(s, st) for s, st, _ in steps][-2:] == [("verificacion", "en_curso"), ("verificacion", "hecho")]
    assert steps[-1][2]["sin_respaldo"] == 0


def test_a_cancelled_query_never_reaches_the_llm():

    llm = FakeLLM()

    with pytest.raises(QueryCancelled):
        make_pipeline(llm=llm).run("q", cancelled=lambda: True)

    assert llm.prompts == []


def test_without_callbacks_the_result_is_unchanged():

    assert make_pipeline().run("q").answer == "respuesta"
