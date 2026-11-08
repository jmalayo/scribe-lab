import uuid

import pytest
from alembic import command
from sqlalchemy.engine import make_url

from shared.db import (
    AlreadyExists,
    add_to_folder,
    build_explore_engine,
    create_folder,
    create_term,
    delete_folder,
    delete_term,
    list_folders,
    list_vocabulary,
    remove_from_folder,
    rename_folder,
    update_term,
)

ME = uuid.uuid4()
OTHER = uuid.uuid4()


@pytest.fixture
def explore(db):

    config, engine = db
    command.upgrade(config, "heads")
    url = make_url(config.get_main_option("sqlalchemy.url")).render_as_string(hide_password=False)
    role = build_explore_engine(url)

    yield role

    role.dispose()


def test_folders_belong_to_their_client_and_keep_their_documents(explore):

    folder = create_folder(explore, ME, None, "Finanzas")
    create_folder(explore, OTHER, None, "Finanzas")

    assert add_to_folder(explore, folder["id"], ME, None, "lib/a.md")
    assert add_to_folder(explore, folder["id"], ME, None, "lib/a.md")
    assert add_to_folder(explore, folder["id"], ME, None, "lib/b.md")
    assert not add_to_folder(explore, folder["id"], OTHER, None, "lib/c.md")
    assert remove_from_folder(explore, folder["id"], ME, None, "lib/b.md")

    [mine] = list_folders(explore, ME, None)
    assert (mine["nombre"], mine["documentos"]) == ("Finanzas", ["lib/a.md"])
    assert [f["documentos"] for f in list_folders(explore, OTHER, None)] == [[]]


def test_folder_names_are_unique_per_client_ignoring_case(explore):

    first = create_folder(explore, ME, None, "Legal")
    second = create_folder(explore, ME, None, "Otra")

    with pytest.raises(AlreadyExists):
        create_folder(explore, ME, None, "legal")

    with pytest.raises(AlreadyExists):
        rename_folder(explore, second["id"], ME, None, "LEGAL")

    assert rename_folder(explore, first["id"], ME, None, "Contratos")
    assert not rename_folder(explore, first["id"], OTHER, None, "Robada")
    assert not delete_folder(explore, first["id"], OTHER, None)
    assert delete_folder(explore, first["id"], ME, None)
    assert [f["nombre"] for f in list_folders(explore, ME, None)] == ["Otra"]


def test_vocabulary_is_per_client_with_unique_keys(explore):

    term = create_term(explore, ME, None, {"termino": "HPSS", "clave": "hpss", "concepto": "Separación", "accion": "agregado"})

    with pytest.raises(AlreadyExists):
        create_term(explore, ME, None, {"termino": "hpss", "clave": "hpss", "concepto": None, "accion": "oculto"})

    create_term(explore, OTHER, None, {"termino": "hpss", "clave": "hpss", "concepto": None, "accion": "oculto"})
    updated = update_term(explore, term["id"], ME, None, {"concepto": "Separación armónico-percusiva"})

    assert updated["concepto"] == "Separación armónico-percusiva"
    assert update_term(explore, term["id"], OTHER, None, {"concepto": "x"}) is None
    assert [t["accion"] for t in list_vocabulary(explore, OTHER, None)] == ["oculto"]
    assert not delete_term(explore, term["id"], OTHER, None)
    assert delete_term(explore, term["id"], ME, None)
    assert list_vocabulary(explore, ME, None) == []


def test_own_documents_are_unique_per_client_and_deleting_one_cleans_folders_and_summaries(explore):

    from shared.db import (
        create_user_document,
        create_user_summary,
        delete_user_document,
        get_user_document,
        list_user_documents,
        list_user_summaries,
    )

    values = {"nombre": "mio.md", "markdown": "# Mío", "palabras": 2, "sha256": "x"}
    mine = create_user_document(explore, ME, None, values, lambda row_id: f"propio/{row_id}/mio.md")
    create_user_document(explore, OTHER, None, values, lambda row_id: f"propio/{row_id}/mio.md")

    with pytest.raises(AlreadyExists):
        create_user_document(explore, ME, None, values, lambda row_id: f"propio/{row_id}/mio.md")

    folder = create_folder(explore, ME, None, "Propios")
    add_to_folder(explore, folder["id"], ME, None, mine["doc_id"])
    create_user_summary(explore, ME, None, {"doc_id": mine["doc_id"], "titulo": "Mío", "markdown": "- uno"})

    assert get_user_document(explore, OTHER, None, "mio.md")["doc_id"] != mine["doc_id"]
    assert not delete_user_document(explore, OTHER, None, mine["doc_id"])
    assert delete_user_document(explore, ME, None, mine["doc_id"])
    assert list_user_documents(explore, ME, None) == []
    assert list_folders(explore, ME, None)[0]["documentos"] == []
    assert list_user_summaries(explore, ME, None, mine["doc_id"]) == []
    assert len(list_user_documents(explore, OTHER, None)) == 1


def test_the_key_window_is_saved_archived_reactivated_and_marked(explore):

    from shared.db import load_key_questions, save_key_window

    def entry(seed, texto=None):
        return {"semilla": seed, "doc_id": "lib/a.md", "recuperaciones": 5, "texto": texto, "chunks": [{"chunk_id": seed, "doc_id": "lib/a.md"}]}

    save_key_window(explore, [entry("a", "¿a?"), entry("b", "¿b?")], [entry("f")], [])
    first = {r["semilla_chunk_id"]: r for r in load_key_questions(explore)}

    assert [(s, first[s]["estado"], first[s]["posicion"], first[s]["texto"]) for s in "abf"] == [
        ("a", "activa", 1, "¿a?"),
        ("b", "activa", 2, "¿b?"),
        ("f", "fallida", None, None),
    ]

    save_key_window(explore, [{"id": first["b"]["id"], "recuperaciones": 9}], [], [first["a"]["id"]])
    second = {r["semilla_chunk_id"]: r for r in load_key_questions(explore)}

    assert (second["a"]["estado"], second["b"]["estado"], second["b"]["posicion"], second["b"]["recuperaciones"]) == ("obsoleta", "activa", 1, 9)

    save_key_window(explore, [entry("a", "¿a otra vez?")], [], [])
    third = {r["semilla_chunk_id"]: r for r in load_key_questions(explore)}

    assert (third["a"]["estado"], third["a"]["texto"], third["b"]["estado"]) == ("activa", "¿a otra vez?", "archivada")
    assert third["a"]["chunks"] == [{"chunk_id": "a", "doc_id": "lib/a.md"}]


def test_variants_and_uses_are_kept_per_question_and_client(explore):

    from shared.db import (
        add_key_variant,
        key_variants,
        load_key_questions,
        record_key_question_use,
        save_key_window,
        used_key_questions,
    )

    save_key_window(explore, [{"semilla": "a", "doc_id": "lib/a.md", "recuperaciones": 5, "texto": "¿a?", "chunks": [{"chunk_id": "a", "doc_id": "lib/a.md"}]}], [], [])
    [question] = load_key_questions(explore)
    add_key_variant(explore, question["id"], 2, "¿a de otra forma?")
    add_key_variant(explore, question["id"], 2, "¿duplicada?")

    assert key_variants(explore)[question["id"]] == {1: "¿a?", 2: "¿a de otra forma?"}
    assert record_key_question_use(explore, ME, None, question["id"], 1, None)
    assert not record_key_question_use(explore, ME, None, uuid.uuid4(), 1, None)
    assert used_key_questions(explore, ME, None) == {question["id"]: {1}}
    assert used_key_questions(explore, OTHER, None) == {}
