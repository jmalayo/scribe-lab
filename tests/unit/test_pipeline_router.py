import pytest

from shared.router import Router
from tests.unit.test_pipeline import FakeLLM, make_config, make_pipeline
from tests.unit.test_pipeline_steps import collect
from tests.unit.test_router import make_classifier

ROUTER_ON = {"router": {"enabled": True}}


def routed_pipeline(router=None, llm=None):

    return make_pipeline(config=make_config(**ROUTER_ON), router=router or Router(None), llm=llm)


def test_router_enabled_requires_a_router():

    with pytest.raises(ValueError):
        make_pipeline(config=make_config(**ROUTER_ON))


def test_a_greeting_gets_the_fixed_message_without_search_or_llm():

    llm = FakeLLM()
    pipeline = routed_pipeline(llm=llm)
    steps, on_step = collect()
    result = pipeline.run("hola", on_step=on_step)

    assert result.answer.startswith("¡Hola! Respondo preguntas sobre estos documentos: `doc.md`")
    assert (result.route, result.route_source, result.route_confidence) == ("saludo_cortesia", "regla", 1.0)
    assert result.chunks == [] and result.model is None
    assert llm.prompts == []
    assert pipeline.embedder.texts == []
    assert [s for s, _, _ in steps] == ["enrutador"]
    assert steps[0][2]["ruta"] == "saludo_cortesia"
    assert set(result.latencies_ms) == {"router", "total"}


def test_a_thank_you_gets_the_closing_message():

    assert routed_pipeline().run("muchas gracias").answer.startswith("¡De nada!")


def test_a_content_question_embeds_once_and_reuses_the_vector_for_search():

    llm = FakeLLM()
    router = Router(make_classifier(classes=("corpus", "fuera_de_alcance", "resumen_documento")))
    pipeline = routed_pipeline(router=router, llm=llm)
    steps, on_step = collect()
    result = pipeline.run("¿qué pasó?", on_step=on_step)

    assert pipeline.embedder.texts == ["¿qué pasó?"]
    assert result.answer == "respuesta"
    assert (result.route, result.route_predicted, result.route_source) == ("corpus", "resumen_documento", "clasificador")
    assert [s for s, _, _ in steps][:2] == ["enrutador", "busqueda"]
    assert {"router", "embedding", "retrieval", "llm", "total"} <= set(result.latencies_ms)
    assert len(llm.prompts) == 1


def test_an_active_fixed_route_answers_without_search():

    classifier = make_classifier(min_confidence=0.3, classes=("corpus", "resumen_documento", "fuera_de_alcance"))
    router = Router(classifier, ("fuera_de_alcance",))
    pipeline = routed_pipeline(router=router)
    result = pipeline.run("¿cuál es la capital de Francia?")

    assert result.route == "fuera_de_alcance"
    assert result.answer.startswith("Solo puedo responder sobre los documentos de este proyecto: `doc.md`")
    assert pipeline.client.calls == [("corpus_demo", "scroll")]


def test_without_router_the_result_has_no_route():

    result = make_pipeline().run("q")

    assert (result.route, result.route_predicted, result.route_confidence) == (None, None, None)
