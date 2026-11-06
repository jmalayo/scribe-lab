import json

from shared import corpus_stats, summaries, tables
from shared.llm import LLMResult

DOCS = {
    "a.md": "HPSS separa. El HPSS tarda. Random Forest gana. workers y worker.",
    "b.md": "Aquí HPSS una vez. Spotify y Spotify.",
}
CHUNKS = [
    {"document": "a.md", "text": "HPSS separa. El HPSS tarda.", "tables": "[]"},
    {"document": "a.md", "text": "Random Forest gana.", "tables": [{"text_content": "| workers | 3 |"}]},
    {"document": "b.md", "text": "Aquí HPSS una vez.", "tables": []},
    {"document": "b.md", "text": "Spotify y Spotify.", "tables": []},
]


class FakeLLM:

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, messages, json_format=False):
        self.prompts.append(messages[-1]["content"])
        reply = self.replies.pop(0)
        return LLMResult(text=reply if isinstance(reply, str) else json.dumps(reply))


def index():
    return corpus_stats.CorpusIndex.build(DOCS, CHUNKS)


def test_mentions_count_aliases_per_document_and_chunks():
    result = corpus_stats.answer(index(), corpus_stats.StatsRequest("menciones", "HPSS", "todos"))

    assert result.data["menciones"] == 3
    assert result.data["por_documento"] == {"a.md": 2, "b.md": 1}
    assert result.data["fragmentos"] == 2
    assert corpus_stats.unsupported_numbers(result.text, result.numbers) == []
    assert "Busqué «HPSS», «separación armónico-percusiva»" in result.text


def test_zero_results_list_the_terms_searched():
    result = corpus_stats.answer(index(), corpus_stats.StatsRequest("menciones", "XGBoost", "todos"))

    assert result.text.startswith("0 con estos términos: «XGBoost»")
    assert "no se menciona" not in result.text


def test_zero_results_in_one_document():
    result = corpus_stats.answer(index(), corpus_stats.StatsRequest("menciones", "Spotify", "a.md"))

    assert result.text == "0 con estos términos: «Spotify» en `a.md`."


def test_top_document_reports_total_from_script():
    result = corpus_stats.answer(index(), corpus_stats.StatsRequest("documento_top", "HPSS", "todos"))

    assert "`a.md`, con 2 de 3 menciones" in result.text
    assert corpus_stats.unsupported_numbers(result.text, result.numbers) == []


def test_unknown_term_asks_instead_of_counting():
    result = corpus_stats.answer(index(), corpus_stats.StatsRequest("documentos", "ninguno", "todos"))

    assert result.text.endswith("¿Cuál quieres?")


def test_size_of_corpus_and_document():
    whole = corpus_stats.answer(index(), corpus_stats.StatsRequest("tamano", "ninguno", "todos"))
    one = corpus_stats.answer(index(), corpus_stats.StatsRequest("tamano", "ninguno", "b.md"))

    assert "2 documentos y 4 fragmentos" in whole.text
    assert f"2 de los 4 fragmentos del corpus y {len(DOCS['b.md'])} caracteres" in one.text


def test_unsupported_numbers_ignore_quoted_terms_and_file_names():
    assert corpus_stats.unsupported_numbers("Busqué «MERT-v1-95M» en `x2.md`: 4 menciones", {"4"}) == []
    assert corpus_stats.unsupported_numbers("Hay 5 menciones", {"4"}) == ["5"]


def test_topics_draft_is_rejected_when_it_adds_a_number():
    llm = FakeLLM(["hpss aparece 99 veces"])
    idx = index()
    result = corpus_stats.answer(idx, corpus_stats.StatsRequest("temas", "ninguno", "a.md"), llm)

    assert result.data["redaccion_llm"]["aceptada"] is False
    assert result.text.startswith("Términos más distintivos de `a.md`")


def test_extract_request_falls_back_on_values_outside_the_lists():
    llm = FakeLLM([{"operacion": "contar", "termino": "Kubernetes", "documento": "z.md"}])
    request = corpus_stats.extract_request(llm, "¿Cuántas veces aparece Kubernetes?", ["a.md", "b.md"])

    assert request == corpus_stats.StatsRequest("menciones", "ninguno", "todos")


def test_extract_request_drops_term_and_document_absent_from_the_question():
    llm = FakeLLM([{"operacion": "menciones", "termino": "kernel", "documento": "a.md"}])
    request = corpus_stats.extract_request(llm, "¿Cuántas veces aparece Kubernetes?", ["a.md", "b.md"])

    assert request == corpus_stats.StatsRequest("menciones", "ninguno", "todos")


def test_extract_request_keeps_alias_named_in_the_question():
    llm = FakeLLM([{"operacion": "menciones", "termino": "HPSS", "documento": "a.md"}])
    request = corpus_stats.extract_request(llm, "¿Cuántas veces sale la separación armónico-percusiva en a.md?", ["a.md"])

    assert request == corpus_stats.StatsRequest("menciones", "HPSS", "a.md")


def test_summary_claims_split_bullets_and_sentences():
    text = "- Es un plan. No se ejecutó.\n* Usa MERT a 24000 Hz\nResumen:\n1. Tiene 96 canciones."

    assert summaries.claims(text) == ["Es un plan.", "No se ejecutó.", "Usa MERT a 24000 Hz", "Tiene 96 canciones."]


CHUNK = {"chunk_id": "c1", "doc_id": "lib/bench.md", "text": "Tiempos con HPSS:", "tables": [
    {"text_content": "| Workers | Total (s) |\n| --- | --- |\n| 16    | 103.48 |"}
]}


def cell(valor, cita):
    return {"columna": "Total (s)", "valor": valor, "fuente": "bench.md", "cita": cita}


def test_verify_cell_accepts_literal_quote_of_the_row():
    result = tables.verify_cell(cell("103.48", "| 16 | 103.48 |"), "16", [CHUNK])

    assert result["estado"] == "verificada"
    assert result["documento"] == "lib/bench.md"


def test_verify_cell_rejects_quote_not_in_fragments():
    assert tables.verify_cell(cell("103.48", "16 workers: 103.48"), "16", [CHUNK])["motivo"] == "cita_no_literal"


def test_verify_cell_rejects_number_outside_quote():
    assert tables.verify_cell(cell("104", "| 16 | 103.48 |"), "16", [CHUNK])["motivo"] == "numero_fuera_de_cita"


def test_verify_cell_rejects_quote_of_another_row():
    assert tables.verify_cell(cell("103.48", "103.48"), "16", [CHUNK])["motivo"] == "cita_de_otra_fila"


def test_verify_cell_keeps_not_found():
    assert tables.verify_cell(cell("No encontrado", ""), "16", [CHUNK])["estado"] == "no_encontrado"


def test_render_escapes_pipes_and_marks_rejected_cells():
    rows = [{"fila": "a|b", "celdas": [
        {"valor": "1", "estado": "verificada", "documento": "lib/x.md"},
        {"valor": "9", "estado": "rechazada", "documento": ""},
        {"valor": "no encontrado", "estado": "no_encontrado", "documento": ""},
    ]}]
    text = tables.render("Lista todas", ["K", "V1", "V2", "V3"], rows)

    assert "| a\\|b | 1 | no está en los documentos | no encontrado |" in text
    assert "Fuentes: `x.md`." in text
    assert tables.MISSING_ROWS_NOTE in text


def test_build_table_retrieves_per_row():
    llm = FakeLLM([
        {"columnas": ["Workers", "Total (s)"], "filas": ["16"]},
        {"celdas": [{"columna": "Total (s)", "valor": "103.48", "fuente": "bench.md", "cita": "| 16 | 103.48 |"}]},
    ])
    queries = []

    def retrieve(query):
        queries.append(query)
        return [CHUNK]

    result = tables.build_table(llm, retrieve, "Tabla de workers con HPSS")

    assert queries == ["Tabla de workers con HPSS", "Tabla de workers con HPSS 16"]
    assert result["filas"][0]["celdas"][0]["estado"] == "verificada"
    assert "| 16 | 103.48 |" in result["markdown"]


def test_sections_split_on_second_level_headings_and_skip_short_ones():
    body = "x" * 250
    text = f"# Título\n{body}\n## Uno\n{body}\n### Sub\n{body}\n## Corta\nnada"

    assert [t for t, _ in summaries.sections(text)] == ["Introducción", "Uno"]
    assert "### Sub" in summaries.sections(text)[1][1]


def test_summary_by_section_calls_the_model_once_per_section():
    llm = FakeLLM(["- a", "- b"])
    body = "y" * 250

    assert summaries.generate_summary_by_section(llm, "d.md", f"{body}\n## S\n{body}") == "- a\n- b"
    assert "Sección: S" in llm.prompts[1]


def test_claims_skip_code_fences():
    assert summaries.claims("```\nscore = 1\n```") == ["score = 1"]


def test_strict_citation_adds_the_rule_to_the_row_prompt():
    llm = FakeLLM([{"celdas": []}])
    tables.extract_row(llm, "pedido", ["K", "V"], "16", [CHUNK], strict_citation=True)

    assert "la cita es obligatoria" in llm.prompts[0]


def test_detect_document_by_name_or_alias():
    names = ["music-tagger-benchmark.md", "tagger-music-genesis.md"]

    assert corpus_stats.detect_document("¿Cuántos fragmentos tiene music-tagger-benchmark.md?", names) == "music-tagger-benchmark.md"
    assert corpus_stats.detect_document("¿Qué dice genesis sobre HPSS?", names) == "tagger-music-genesis.md"
    assert corpus_stats.detect_document("¿Cuántas veces aparece HPSS?", names) == "todos"


def test_document_by_code_ignores_the_model_document():
    llm = FakeLLM([{"operacion": "tamano", "termino": "ninguno"}])
    request = corpus_stats.extract_request(llm, "¿Cuántos fragmentos tiene b.md?", ["a.md", "b.md"], document_by_code=True)

    assert request == corpus_stats.StatsRequest("tamano", "ninguno", "b.md")


def test_table_records_keep_section_headers_rows_and_source_lines():
    text = "# Doc\n## Tiempos\n| Workers | Total (s) |\n| --- | --- |\n| 16 | 103.48 |\n| 1 | 379.62 |\n\nfin"
    records = tables.table_records({"bench.md": text})

    assert records == [{
        "id": "bench#1", "tipo": "tabla", "documento": "bench.md", "seccion": "Tiempos", "encabezados": ["Workers", "Total (s)"],
        "filas": [["16", "103.48"], ["1", "379.62"]], "lineas": ["| 16 | 103.48 |", "| 1 | 379.62 |"],
    }]


def test_assemble_takes_values_from_the_record_and_marks_absent_rows():
    record = tables.table_records({"bench.md": "## T\n| Workers | Total (s) |\n| --- | --- |\n| 16    | 103.48 |"})[0]
    chunk = {**CHUNK, "doc_id": "lib/bench.md"}
    parts = {"columnas": ["Total (s)"], "filas": ["16"], "filas_ausentes": ["32"], "columnas_ausentes": []}
    built = tables.assemble(record, parts, [chunk])

    assert built["filas"][0]["celdas"][0]["estado"] == "verificada"
    assert built["filas"][1] == {"fila": "32", "celdas": [{"columna": "Total (s)", "valor": "no encontrado", "fuente": "", "cita": "", "estado": "no_encontrado", "motivo": "", "documento": ""}]}


def test_save_table_records_writes_one_file_per_library(tmp_path):
    from shared.ingest import SourceDoc

    docs = [SourceDoc("lib/a.md", "lib", "| K | V |\n| --- | --- |\n| x | 1 |")]

    assert tables.save_table_records(docs, str(tmp_path)) == {"lib": 1}
    assert json.loads((tmp_path / "tablas" / "lib.json").read_text())[0]["filas"] == [["x", "1"]]


def test_bullet_lists_of_three_or_more_become_records():
    text = (
        "## Variables\n- `A` *(Default: 3)* — hilos.\n- `B/C` *(Default: 5/5)* — intentos.\n- `D` (x)\n\n"
        "Otro archivo\n\n- `E` *(Default: 60)* — umbral.\n- `F` (y)\n"
    )
    records = [r for r in tables.table_records({"r.md": text}) if r["tipo"] == "lista"]

    assert len(records) == 1
    assert records[0]["seccion"] == "Variables"
    assert records[0]["filas"] == [["A", "Default: 3", "hilos."], ["B/C", "Default: 5/5", "intentos."], ["D", "x", ""]]


def test_plain_bullets_are_not_list_records():
    text = "## S\n- uno\n- dos\n- tres\n"

    assert tables.table_records({"r.md": text}) == []


def test_entities_and_missing_rows_by_code():
    record = {"seccion": "Ablación", "encabezados": ["Modelo", "Sin perc_ratio"], "filas": [["Árbol de decisión"], ["Random Forest"]]}
    request = "Tabla comparando Árbol de decisión, Random Forest y XGBoost en balanced accuracy"

    assert tables.entities(request) == ["Árbol", "Random Forest", "XGBoost"]
    assert tables.missing_entities(request, record, "texto sin el modelo") == ["XGBoost"]
    assert tables.covers(record, request)


def test_ranked_by_similarity_orders_by_cosine():
    ranked = tables.ranked_by_similarity([1.0, 0.0], {"a": [0.0, 1.0], "b": [1.0, 0.1]})

    assert [rid for rid, _ in ranked] == ["b", "a"]


def test_subject_strips_the_table_request_prefix():
    assert tables.subject("Tabla del costo por consulta de Nova Micro.") == "costo por consulta de Nova Micro"


def test_options_are_shown_only_when_the_first_two_are_close():
    assert tables.options_to_show([("a", 0.03), ("b", 0.0299), ("c", 0.02)], margin=0.001) == ["a", "b", "c"]
    assert tables.options_to_show([("a", 0.03), ("b", 0.02)], margin=0.001) == ["a"]


def test_no_table_when_every_named_row_is_missing():
    record = {"seccion": "S", "encabezados": ["Modelo"], "filas": [["Random Forest"]]}

    assert tables.all_rows_missing("Costo de Nova Micro y Nova Lite", [record])
    assert not tables.all_rows_missing("Random Forest y XGBoost", [record])
    assert not tables.all_rows_missing("tabla de los enfoques", [record])
