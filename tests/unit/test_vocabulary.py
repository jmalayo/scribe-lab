from shared.vocabulary import (
    Vocabulary,
    candidates,
    mentions,
    normalize,
    retrieval_counts,
    term_key,
)

LONG = "texto suficientemente largo para contar como fragmento útil del documento"


def chunk(chunk_id, text, doc_id="lib/a.md", tables=None):

    return {"chunk_id": chunk_id, "doc_id": doc_id, "text": text, "tables": tables or []}


CHUNKS = [
    chunk("c1", f"HPSS acumula el 87 % del tiempo con `perc_ratio`. {LONG}"),
    chunk("c2", f"El Random Forest supera al árbol; HPSS sigue caro. {LONG}"),
    chunk("c3", f"Los workers comparten cookies. Los workers usan `yt-dlp`. {LONG}", "lib/b.md"),
    chunk("c4", "Para obtenerla:"),
    chunk("c5", f"Hola documento con configuración y ejecución. {LONG}", "lib/b.md"),
    chunk("c6", f"Una tabla de resultados. {LONG}", tables=[{"text_content": "| CLAP | 16.8 |"}]),
]


def test_normalize_and_keys_ignore_case_accents_plurals_and_separators():

    assert normalize("  Extracción   ÁRBOL ") == "extraccion arbol"
    assert term_key("Random Forests") == term_key("random forest")
    assert term_key("perc_ratio") == term_key("perc ratio") == "perc ratio"


def test_candidates_keep_technical_terms_and_drop_generic_words():

    found = {value for value, _ in candidates("La configuración de HPSS y `perc_ratio` con Random Forest, UNA vez, en `doc.md`.")}

    assert {"HPSS", "perc_ratio", "Random Forest"} <= found
    assert not {"configuración", "UNA", "doc.md"} & found


def test_vocabulary_reads_tables_and_skips_terms_in_most_chunks():

    vocabulary = Vocabulary.build(CHUNKS)

    assert {"hpss", "clap", "random forest", "perc ratio", "yt-dlp".replace("-", " ")} <= set(vocabulary.terms)
    assert vocabulary.terms["hpss"].documentos == ["lib/a.md"]
    assert "configuracion" not in vocabulary.terms


def test_mentions_count_each_distinct_question_once():

    vocabulary = Vocabulary.build(CHUNKS)
    rows = [
        {"pregunta": "¿Cuánto tarda HPSS?", "pregunta_reescrita": None, "chunk_id": "c1"},
        {"pregunta": "¿cuánto tarda hpss? ", "pregunta_reescrita": None, "chunk_id": "c2"},
        {"pregunta": "¿y su precisión?", "pregunta_reescrita": "precisión del Random Forest", "chunk_id": "c2"},
        {"pregunta": "Hola, ¿cómo estás?", "pregunta_reescrita": None, "chunk_id": "c4"},
    ]

    counted = mentions(vocabulary, rows)

    assert counted["hpss"] == 1
    assert counted["random forest"] == 1


def test_retrieval_counts_drop_questions_without_terms_and_short_chunks():

    vocabulary = Vocabulary.build(CHUNKS)
    texts = {c["chunk_id"]: c["text"] for c in CHUNKS}
    rows = [
        {"pregunta": "¿Cuánto tarda HPSS?", "chunk_id": "c1"},
        {"pregunta": "¿Cuánto tarda HPSS?", "chunk_id": "c4"},
        {"pregunta": "¿Cuánto tarda HPSS?", "chunk_id": "c1"},
        {"pregunta": "¿Qué hace HPSS con los workers?", "chunk_id": "c1"},
        {"pregunta": "Hola, ¿en qué me ayudas?", "chunk_id": "c1"},
    ]

    assert retrieval_counts(vocabulary, rows, texts) == {"c1": 2}
