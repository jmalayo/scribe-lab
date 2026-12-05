import json

import pytest

from shared.answers import (
    ANSWER_SCHEMA,
    closest_documents,
    no_answer_text,
    parse_structured,
    render,
)
from tests.unit.test_pipeline import FakeLLM, make_chunk, make_config, make_pipeline


def payload(**fields):

    return json.dumps({"estado": "respondida", "respuesta": "", "falta": "", "tema": ""} | fields, ensure_ascii=False)


def test_valid_json_is_parsed_even_with_text_around_it():

    parsed = parse_structured("Aquí va:\n" + payload(respuesta="HPSS usa filtrado por mediana.") + "\nfin")

    assert (parsed.state, parsed.answer) == ("respondida", "HPSS usa filtrado por mediana.")


@pytest.mark.parametrize("raw", ["No lo sé según el contexto proporcionado.", "{no es json}", payload(estado="tal_vez", respuesta="x")])
def test_free_text_or_unknown_states_are_invalid_and_keep_the_text(raw):

    parsed = parse_structured(raw)

    assert parsed.state == "invalido"
    assert parsed.answer == raw.strip()


def test_an_empty_answer_counts_as_no_se():

    assert parse_structured(payload(estado="respondida", respuesta="  ")).state == "no_se"


def test_no_se_is_rendered_by_code_with_the_closest_documents():

    chunks = [make_chunk(0, 0.9) | {"doc_id": "m/b.md"}, make_chunk(1, 0.8) | {"doc_id": "m/b.md"}, make_chunk(2, 0.7) | {"doc_id": "m/a.md"}]
    text = render(parse_structured(payload(estado="no_se", tema="XGBoost")), chunks)

    assert closest_documents(chunks) == ["b.md", "a.md"]
    assert text == "No encontré información sobre «XGBoost» en los documentos. Los más cercanos son: `b.md`, `a.md`. ¿Quieres que te muestre algo de ellos?"
    assert no_answer_text("", []) == "No encontré información sobre esto en los documentos."


def test_parcial_adds_what_is_missing():

    text = render(parse_structured(payload(estado="parcial", respuesta="Usa kernel 31.", falta="por qué 31")), [])

    assert text == "Usa kernel 31.\n\nLo que no está en los documentos: por qué 31"


def test_prompt_v2_asks_for_json_and_marks_no_se_as_abstention():

    llm = FakeLLM(text=payload(estado="no_se", tema="Kubernetes"))
    pipeline = make_pipeline(config=make_config(prompt_version="v2"), llm=llm)
    result = pipeline.run("¿Cómo se despliega en Kubernetes?")

    assert llm.formats == [ANSWER_SCHEMA]
    assert "Pregunta: ¿Cómo se despliega en Kubernetes?" in llm.prompts[0]
    assert (result.answer_status, result.abstained) == ("no_se", True)
    assert result.answer.startswith("No encontré información sobre «Kubernetes» en los documentos. Los más cercanos son: `doc.md`.")


def test_prompt_v1_keeps_free_text_and_marks_its_exact_abstention():

    abstained = make_pipeline(llm=FakeLLM(text="No lo sé según el contexto proporcionado.")).run("q")
    answered = make_pipeline(llm=FakeLLM(text="No lo sé según el contexto proporcionado, pero dice X.")).run("q")

    assert (abstained.answer_status, abstained.abstained) == (None, True)
    assert answered.abstained is False


@pytest.mark.parametrize("version", ["v2a", "v2b"])
def test_binary_prompts_extend_v1_and_ask_for_two_states(version):

    from shared.answers import BINARY_SCHEMA
    from shared.prompts import ANSWER_PROMPT_V1, ANSWER_PROMPTS

    llm = FakeLLM(text=json.dumps({"estado": "respondida", "respuesta": "16 workers."}))
    result = make_pipeline(config=make_config(prompt_version=version), llm=llm).run("q")

    assert ANSWER_PROMPTS[version].startswith(ANSWER_PROMPT_V1)
    assert ("Usa \"no_se\" solo si" in ANSWER_PROMPTS[version]) == (version == "v2b")
    assert "parcial" not in ANSWER_PROMPTS[version] and "no definen" not in ANSWER_PROMPTS[version]
    assert llm.formats == [BINARY_SCHEMA]
    assert (result.answer, result.answer_status) == ("16 workers.", "respondida")
