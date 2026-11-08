import threading
from collections import Counter

import structlog

from shared.db import load_key_questions, retrieval_rows, save_key_window
from shared.explore import Catalog, doc_name, tables_of
from shared.key_questions import (
    DUPLICATE_SIMILARITY,
    GROUP_TOP,
    MAX_GENERATIONS,
    MAX_QUESTION_WORDS,
    QUESTION_SCHEMA,
    WINDOW,
    Stored,
    build_group,
    co_retrieval,
    cosine,
    is_spanish,
    overlaps,
    parse_question,
    plan_window,
    prompt_messages,
    ranked_seeds,
    round_trip,
)
from shared.retrieval import dense_search_vector

logger = structlog.get_logger("app.key_questions")

WINDOW_DAYS = 30
SIMILAR_LIMIT = 6


def stored_from(row: dict) -> Stored:

    return Stored(
        id=row["id"],
        semilla_chunk_id=row["semilla_chunk_id"],
        estado=row["estado"],
        recuperaciones=row["recuperaciones"],
        chunks=[c["chunk_id"] for c in row["chunks"]],
        texto=row.get("texto"),
        posicion=row.get("posicion"),
    )


def generate(pipeline, group: list[dict], window_vectors: list[list[float]], window_groups: list[list[str]]) -> tuple[str | None, str]:

    raw = pipeline.llm.chat(prompt_messages(group, doc_name), json_format=QUESTION_SCHEMA).text
    question = parse_question(raw)
    ids = [c["chunk_id"] for c in group]

    if not question or len(question.split()) > MAX_QUESTION_WORDS + 5:
        return None, "formato"

    if not is_spanish(question):
        return None, "idioma"

    retrieved = [c["chunk_id"] for c in pipeline.retrieve(question, top_k=GROUP_TOP).chunks]

    if not round_trip(retrieved, ids[0], ids):
        return None, "ida_y_vuelta"

    vector = pipeline.embed(question)

    if any(cosine(vector, other) >= DUPLICATE_SIMILARITY for other in window_vectors) or overlaps(ids, window_groups):
        return None, "duplicada"

    return question, "ok"


class KeyQuestions:

    def __init__(self):

        self._lock = threading.Lock()
        self.running = False

    def _state(self, catalog: Catalog, engine) -> tuple[list[dict], Counter, list[tuple[str, int]], dict[str, Stored], list[dict]]:

        rows = retrieval_rows(engine, WINDOW_DAYS)
        counts = catalog.counts(rows)
        loaded = load_key_questions(engine)
        stored = {row["semilla_chunk_id"]: stored_from(row) for row in loaded}
        active = {row["semilla_chunk_id"] for row in loaded if row["estado"] == "activa"}
        ranked = ranked_seeds(counts, set(catalog.texts), active)

        return rows, counts, ranked, stored, loaded

    def active(self, engine) -> list[dict]:

        return sorted((row for row in load_key_questions(engine) if row["estado"] == "activa"), key=lambda r: r["posicion"] or 0)

    def check(self, pipeline, catalog: Catalog, engine) -> bool:

        if self.running:
            return True

        _, _, ranked, stored, loaded = self._state(catalog, engine)
        plan = plan_window(ranked, stored, set(catalog.texts))
        current = [row["semilla_chunk_id"] for row in sorted(loaded, key=lambda r: r["posicion"] or 0) if row["estado"] == "activa"]

        if plan.pending:
            self.start(pipeline, catalog, engine)
            return True

        if plan.seeds != current or self._obsolete(loaded, catalog):
            self._save(plan, {}, [], loaded, catalog, engine)

        return False

    def start(self, pipeline, catalog: Catalog, engine) -> None:

        if not self._lock.acquire(blocking=False):
            return

        self.running = True

        def work() -> None:
            try:
                self.refresh(pipeline, catalog, engine)
            except Exception:
                logger.exception("key_questions_refresh_failed")
            finally:
                self.running = False
                self._lock.release()

        threading.Thread(target=work, name="preguntas-clave", daemon=True).start()

    def _obsolete(self, loaded: list[dict], catalog: Catalog) -> list:

        return [
            row["id"]
            for row in loaded
            if row["estado"] in ("activa", "archivada") and not {c["chunk_id"] for c in row["chunks"]} <= set(catalog.texts)
        ]

    def _save(self, plan, generated: dict, failed: list[dict], loaded: list[dict], catalog: Catalog, engine) -> None:

        window = []

        for seed, n, found in plan.window[:WINDOW]:
            if found is not None and found.id is not None:
                window.append({"id": found.id, "recuperaciones": n})
            elif seed in generated:
                window.append(generated[seed] | {"recuperaciones": n})

        save_key_window(engine, window, failed, self._obsolete(loaded, catalog))

    def refresh(self, pipeline, catalog: Catalog, engine, budget: int = MAX_GENERATIONS) -> dict:

        rows, _, ranked, stored, loaded = self._state(catalog, engine)
        together = co_retrieval(catalog.vocabulary, rows)
        existing = set(catalog.texts)
        generated: dict[str, dict] = {}
        failed: list[dict] = []
        vectors: dict[str, list[float]] = {}
        calls = 0

        while True:
            plan = plan_window(ranked, stored, existing)

            if not plan.pending or calls >= budget:
                break

            seed, n = plan.pending[0]
            chunk = catalog.by_id[seed]
            vector = pipeline.embed(catalog.texts[seed])
            similar = {
                c["chunk_id"]: c["score"]
                for c in dense_search_vector(pipeline.client, pipeline.config.collection, vector, SIMILAR_LIMIT)
            }
            group = build_group(chunk, catalog.by_document, catalog.by_id, together.get(seed, Counter()), similar, catalog.texts)
            window_texts = [st.texto for _, _, st in plan.window if st and st.texto]
            window_vectors = [vectors.get(t) or vectors.setdefault(t, pipeline.embed(t)) for t in window_texts]
            window_groups = [st.chunks for _, _, st in plan.window if st]
            question, reason = generate(pipeline, group, window_vectors, window_groups)
            calls += 1
            entry = {"semilla": seed, "doc_id": chunk["doc_id"], "recuperaciones": n, "chunks": [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"]} for c in group]}
            logger.info("key_question_generated", seed=seed, chunks=len(group), result=reason)

            if question is None:
                failed.append(entry)
                stored[seed] = Stored(id=None, semilla_chunk_id=seed, estado="fallida", recuperaciones=n, chunks=[])
                continue

            generated[seed] = entry | {"texto": question}
            stored[seed] = Stored(id=None, semilla_chunk_id=seed, estado="activa", recuperaciones=n, chunks=[c["chunk_id"] for c in group], texto=question)

        self._save(plan, generated, failed, loaded, catalog, engine)

        return {"llamadas": calls, "generadas": len(generated), "fallidas": len(failed), "ventana": len(plan.window)}


def describe(row: dict, catalog: Catalog, counts: Counter, full: bool = False) -> dict:

    fragments = []

    for ref in row["chunks"]:
        chunk = catalog.by_id.get(ref["chunk_id"], {})
        item = {"chunk_id": ref["chunk_id"], "doc_id": ref["doc_id"], "n": int(chunk.get("chunk_index") or 0) + 1}

        if full:
            item |= {"texto": chunk.get("text", ""), "tablas": tables_of(chunk), "recuperaciones": counts.get(ref["chunk_id"], 0)}

        fragments.append(item)

    return {
        "id": str(row["id"]),
        "texto": row["texto"] or "",
        "fragmentos": fragments,
        "documentos": list(dict.fromkeys(ref["doc_id"] for ref in row["chunks"])),
        "recuperaciones": row["recuperaciones"],
    }
