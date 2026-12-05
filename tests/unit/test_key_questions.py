from collections import Counter

from app.key_questions import KeyQuestions, describe, generate
from shared.explore import Catalog
from shared.key_questions import (
    Stored,
    build_group,
    clean_question,
    is_spanish,
    overlaps,
    parse_question,
    plan_window,
    ranked_seeds,
    round_trip,
)

LONG = "texto suficientemente largo para contar como fragmento útil del documento"


def chunk(cid, index, doc="lib/a.md", text=None):

    return {"chunk_id": cid, "doc_id": doc, "chunk_index": index, "text": text or f"HPSS {cid} {LONG}", "tables": []}


CHUNKS = [chunk("s", 5), chunk("n1", 4), chunk("n2", 7), chunk("far", 20), chunk("b1", 0, "lib/b.md"), chunk("c1", 0, "lib/c.md"), chunk("d1", 0, "lib/d.md")]


def test_spanish_check_and_question_cleanup():

    assert is_spanish("¿Qué balanced accuracy obtuvo el Random Forest?")
    assert not is_spanish("What is the balanced accuracy of the Random Forest?")
    assert clean_question('  "Qué mide HPSS" ') == "¿Qué mide HPSS?"
    assert parse_question('{"pregunta": "¿Qué mide HPSS?"}') == "¿Qué mide HPSS?"
    assert parse_question('texto {"pregunta": "Qué mide HPSS"} roto') == "¿Qué mide HPSS?"
    assert parse_question("sin json") == ""


def test_seeds_need_more_than_three_retrievals_and_ties_keep_the_active_one():

    counts = Counter({"a": 5, "b": 4, "c": 4, "d": 3, "fuera": 9})

    assert ranked_seeds(counts, {"a", "b", "c", "d"}, {"c"}) == [("a", 5), ("c", 4), ("b", 4)]


def test_group_takes_co_retrieved_neighbors_and_similar_chunks_up_to_four_and_three_documents():

    by_id = {c["chunk_id"]: c for c in CHUNKS}
    by_document = {}

    for c in CHUNKS:
        by_document.setdefault(c["doc_id"], []).append(c)

    texts = {c["chunk_id"]: c["text"] for c in CHUNKS}
    group = build_group(by_id["s"], by_document, by_id, Counter({"b1": 3, "c1": 2, "far": 1}), {"d1": 0.8, "far": 0.5}, texts)

    assert [c["chunk_id"] for c in group] == ["s", "b1", "c1", "n1"]
    assert len({c["doc_id"] for c in group}) == 3


def test_round_trip_and_overlap_rules():

    retrieved = ["x", "s", "y", "z", "w", "g1", "o1", "o2", "o3", "o4"]

    assert round_trip(retrieved, "s", ["s", "g1", "g2", "g3"])
    assert not round_trip(retrieved, "s", ["s", "g2", "g3", "g4"])
    assert not round_trip(["a", "b", "c", "d", "e", "s"], "s", ["s"])
    assert overlaps(["a", "b", "c"], [["b", "c", "x"]])
    assert not overlaps(["a", "b", "c"], [["c", "x"]])


def stored(seed, estado="activa", chunks=None, n=4):

    return Stored(id=f"id-{seed}", semilla_chunk_id=seed, estado=estado, recuperaciones=n, chunks=chunks or [seed], texto=f"¿{seed}?")


def test_the_window_reuses_questions_and_only_new_seeds_need_the_llm():

    ranked = [("a", 9), ("b", 8), ("c", 7), ("d", 6), ("e", 5)]
    found = {
        "a": stored("a", chunks=["a", "c"]),
        "b": stored("b", "archivada"),
        "d": stored("d", "fallida", n=4),
        "e": stored("e", chunks=["e", "borrado"]),
    }

    plan = plan_window(ranked, found, {"a", "b", "c", "d", "e"}, window=4)

    assert plan.seeds == ["a", "b"]
    assert plan.pending == [("e", 5)]


def test_a_failed_seed_is_retried_once_its_retrievals_double():

    plan = plan_window([("d", 8)], {"d": stored("d", "fallida", n=4)}, {"d"})

    assert plan.pending == [("d", 8)]


class FakeLLM:

    provider, model = "fake", "fake"

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def chat(self, messages, json_format=False):
        self.calls += 1
        return type("R", (), {"text": self.answers.pop(0)})()


class FakePipeline:

    def __init__(self, answers, retrieved):
        self.llm = FakeLLM(answers)
        self.retrieved = retrieved
        self.client = None
        self.config = type("C", (), {"collection": "corpus"})()

    def retrieve(self, question, top_k=None):
        return type("R", (), {"chunks": [{"chunk_id": c} for c in self.retrieved]})()

    def embed(self, text):
        return [1.0, 0.0] if "HPSS" in text else [0.0, 1.0]


def test_generate_checks_language_round_trip_and_duplicates():

    group = [chunk("s", 5), chunk("n1", 4)]

    ok = generate(FakePipeline(['{"pregunta": "¿Qué mide HPSS en el segmento?"}'], ["s", "n1"]), group, [], [])
    english = generate(FakePipeline(['{"pregunta": "What does HPSS measure?"}'], ["s", "n1"]), group, [], [])
    lost = generate(FakePipeline(['{"pregunta": "¿Qué mide HPSS en el segmento?"}'], ["x"]), group, [], [])
    duplicate = generate(FakePipeline(['{"pregunta": "¿Qué mide HPSS en el segmento?"}'], ["s", "n1"]), group, [[1.0, 0.0]], [])

    assert ok == ("¿Qué mide HPSS en el segmento?", "ok")
    assert [english[1], lost[1], duplicate[1]] == ["idioma", "ida_y_vuelta", "duplicada"]


def test_refresh_generates_only_missing_seeds_and_saves_one_window(monkeypatch, tmp_path):

    import app.key_questions as module

    catalog = Catalog(CHUNKS, str(tmp_path), str(tmp_path))
    rows = [{"pregunta": f"¿HPSS {i}?", "chunk_id": cid} for i in range(4) for cid in ("s", "b1")]
    loaded = [{"id": "id-b1", "semilla_chunk_id": "b1", "estado": "activa", "recuperaciones": 4, "posicion": 1, "texto": "¿b1?", "chunks": [{"chunk_id": "b1", "doc_id": "lib/b.md"}]}]
    saved = []
    monkeypatch.setattr(module, "retrieval_rows", lambda engine, days: rows)
    monkeypatch.setattr(module, "load_key_questions", lambda engine: loaded)
    monkeypatch.setattr(module, "save_key_window", lambda engine, window, failed, obsolete: saved.append((window, failed, obsolete)))
    monkeypatch.setattr(module, "dense_search_vector", lambda client, collection, vector, k: [])
    pipeline = FakePipeline(['{"pregunta": "¿Qué mide HPSS en el segmento s?"}'], ["s", "n1", "n2"])

    result = KeyQuestions().refresh(pipeline, catalog, "engine")
    [(window, failed, obsolete)] = saved

    assert result == {"llamadas": 1, "generadas": 1, "fallidas": 0, "ventana": 2}
    assert window[0] == {"id": "id-b1", "recuperaciones": 4}
    assert window[1]["semilla"] == "s" and window[1]["texto"] == "¿Qué mide HPSS en el segmento s?"
    assert (failed, obsolete) == ([], [])


def test_check_reorders_without_the_llm_and_describe_lists_fragments(monkeypatch, tmp_path):

    import app.key_questions as module

    catalog = Catalog(CHUNKS, str(tmp_path), str(tmp_path))
    loaded = [{"id": "id-s", "semilla_chunk_id": "s", "estado": "archivada", "recuperaciones": 4, "posicion": None, "texto": "¿s?", "chunks": [{"chunk_id": "s", "doc_id": "lib/a.md"}]}]
    saved = []
    monkeypatch.setattr(module, "retrieval_rows", lambda engine, days: [{"pregunta": f"¿HPSS {i}?", "chunk_id": "s"} for i in range(4)])
    monkeypatch.setattr(module, "load_key_questions", lambda engine: loaded)
    monkeypatch.setattr(module, "save_key_window", lambda engine, window, failed, obsolete: saved.append(window))

    assert KeyQuestions().check(None, catalog, "engine") is False
    assert saved == [[{"id": "id-s", "recuperaciones": 4}]]

    described = describe(loaded[0], catalog, Counter({"s": 4}), full=True)

    assert described["fragmentos"][0] | {"texto": ""} == {"chunk_id": "s", "doc_id": "lib/a.md", "n": 6, "texto": "", "tablas": [], "recuperaciones": 4}
    assert described["documentos"] == ["lib/a.md"]
