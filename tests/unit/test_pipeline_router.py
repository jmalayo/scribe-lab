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


class StubFallback:

    def __init__(self, route):
        self.route = route

    def predict(self, vector):
        return self.route, 0.9


@pytest.mark.parametrize(("fallback_route", "expected_route", "fixed"), [("meta_capacidad", "meta_capacidad", True), ("corpus", "corpus", False)])
def test_second_chance_after_the_exact_v1_abstention(fallback_route, expected_route, fixed):

    from shared.router import Router
    from tests.unit.test_pipeline import FakeLLM, make_config, make_pipeline

    router = Router(None, (), StubFallback(fallback_route), ("meta_capacidad", "fuera_de_alcance"))
    config = make_config(router={"enabled": True})
    result = make_pipeline(config=config, llm=FakeLLM(text="No lo sé según el contexto proporcionado."), router=router).run("¿Así? ¿Podrías darme ejemplos sobre tu uso?")

    assert result.abstained is True
    assert result.route == expected_route
    assert result.answer.startswith("¡Hola!") is fixed
    assert (result.route_source == "segunda_oportunidad") is fixed
    assert (result.chunks == []) is fixed


def test_second_chance_does_not_touch_answers_with_content():

    from shared.router import Router
    from tests.unit.test_pipeline import FakeLLM, make_config, make_pipeline

    router = Router(None, (), StubFallback("meta_capacidad"), ("meta_capacidad",))
    result = make_pipeline(config=make_config(router={"enabled": True}), llm=FakeLLM(text="HPSS separa."), router=router).run("¿Qué es HPSS?")

    assert (result.answer, result.route, result.abstained) == ("HPSS separa.", "corpus", False)


def test_greeting_template_lists_only_working_features():

    from shared.router import fixed_answer

    text = fixed_answer("meta_capacidad", ["a.md"])

    assert "«¿Cuántas veces aparece HPSS?»" in text
    assert "«Resumen de tagger-music-genesis.md»" in text
    assert "«Mostrar fuente literal», «Ver como tabla» y «¿Dónde nos quedamos?»" in text


class ScoredFallback:

    def __init__(self, route, confidence):
        self.route, self.confidence = route, confidence

    def predict(self, vector):
        return self.route, self.confidence


@pytest.mark.parametrize(
    ("route", "confidence", "expected"),
    [
        ("conversacion_retroalimentacion", 0.61, "Entendido. ¿Quieres que busque más a fondo"),
        ("conversacion_retroalimentacion", 0.59, "No lo sé según el contexto proporcionado."),
        ("saludo_cortesia", 0.95, "¡"),
        ("saludo_cortesia", 0.80, "No lo sé según el contexto proporcionado."),
        ("fuera_de_alcance", 0.30, "Solo puedo responder"),
    ],
)
def test_conversational_fallback_thresholds(route, confidence, expected):

    from shared.router import Router
    from tests.unit.test_pipeline import FakeLLM, make_config, make_pipeline

    routes = ("saludo_cortesia", "conversacion_retroalimentacion", "meta_capacidad", "fuera_de_alcance")
    router = Router(None, (), ScoredFallback(route, confidence), routes)
    result = make_pipeline(config=make_config(router={"enabled": True}), llm=FakeLLM(text="No lo sé según el contexto proporcionado."), router=router).run("Uy, qué palta")

    assert result.answer.startswith(expected)


@pytest.mark.parametrize(("history", "expected"), [((), "¡Hola!"), ((("¿Qué es HPSS?", "HPSS separa."),), "¡De nada! Si necesitas algo más de los documentos, aquí estoy.")])
def test_courtesy_depends_on_previous_turns(history, expected):

    from shared.router import Router
    from tests.unit.test_pipeline import FakeLLM, make_config, make_pipeline

    result = make_pipeline(config=make_config(router={"enabled": True}), llm=FakeLLM(), router=Router(None)).run("hola", history=history)

    assert result.route == "saludo_cortesia"
    assert result.answer.startswith(expected)


def test_courtesy_fallback_after_previous_turns():

    from shared.router import Router
    from tests.unit.test_pipeline import FakeLLM, make_config, make_pipeline

    router = Router(None, (), ScoredFallback("saludo_cortesia", 0.95), ("saludo_cortesia",))
    history = (("¿Qué es HPSS?", "HPSS separa."),)
    result = make_pipeline(config=make_config(router={"enabled": True}), llm=FakeLLM(text="No lo sé según el contexto proporcionado."), router=router).run("Capo, gracias", history=history)

    assert result.answer == "¡De nada! Si necesitas algo más de los documentos, aquí estoy."
