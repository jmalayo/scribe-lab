import threading
from collections import Counter

import structlog

from shared.db import (
    add_key_variant,
    key_variants,
    load_key_questions,
    record_key_question_use,
    retrieval_rows,
    save_key_window,
    used_key_questions,
)
from shared.explore import Catalog, doc_name, tables_of
from shared.key_questions import (
    DUPLICATE_SIMILARITY,
    GROUP_TOP,
    MAX_GENERATIONS,
    MAX_QUESTION_WORDS,
    MAX_VARIANTS,
    QUESTION_SCHEMA,
    TYPED_SIMILARITY,
    USED_SIMILARITY,
    WINDOW,
    Stored,
    build_group,
    client_slots,
    co_retrieval,
    cosine,
    is_spanish,
    overlaps,
    parse_question,
    plan_window,
    prompt_messages,
    ranked_seeds,
    round_trip,
    variant_messages,
)
from shared.retrieval import dense_search_vector
from shared.settings import settings

logger = structlog.get_logger("app.key_questions")

WINDOW_DAYS = 30
SIMILAR_LIMIT = 6
VARIANT_ATTEMPTS = 2


def shared_catalog(state, pipeline) -> Catalog:

    found = getattr(state, "catalog", None)

    if found is None:
        found = Catalog(pipeline.corpus_chunks(), pipeline.config.corpus_dir, settings.summaries_dir)
        state.catalog = found

    return found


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


def check_question(pipeline, question: str, ids: list[str], owner: str | None = None) -> str:

    if not question or len(question.split()) > MAX_QUESTION_WORDS + 5:
        return "formato"

    if not is_spanish(question):
        return "idioma"

    retrieved = [c["chunk_id"] for c in pipeline.retrieve(question, top_k=GROUP_TOP, **({"owner": owner} if owner else {})).chunks]

    return "ok" if round_trip(retrieved, ids[0], ids) else "ida_y_vuelta"


def generate(pipeline, group: list[dict], window_vectors: list[list[float]], window_groups: list[list[str]]) -> tuple[str, str]:

    raw = pipeline.llm.chat(prompt_messages(group, doc_name), json_format=QUESTION_SCHEMA).text
    question = parse_question(raw)
    ids = [c["chunk_id"] for c in group]
    reason = check_question(pipeline, question, ids)

    if reason != "ok":
        return question, reason

    vector = pipeline.embed(question)

    if any(cosine(vector, other) >= DUPLICATE_SIMILARITY for other in window_vectors) or overlaps(ids, window_groups):
        return question, "duplicada"

    return question, "ok"


class KeyQuestions:

    def __init__(self):

        self._lock = threading.Lock()
        self.running = False
        self._variants_lock = threading.Lock()
        self._in_flight: set = set()
        self._attempts: Counter = Counter()

    @property
    def reformulating(self) -> bool:

        return bool(self._in_flight)

    def client_view(self, engine, cliente_id, api_key_id) -> tuple[list[tuple[dict, int, str]], list[dict]]:

        loaded = load_key_questions(engine)
        active = sorted((r for r in loaded if r["estado"] == "activa"), key=lambda r: r["posicion"] or 0)
        archived = [r for r in loaded if r["estado"] == "archivada"]

        return client_slots(active, archived, key_variants(engine), used_key_questions(engine, cliente_id, api_key_id))

    def ensure_variants(self, pipeline, catalog: Catalog, engine, cliente_id, api_key_id, rows: list[dict]) -> None:

        with self._variants_lock:
            pending = [r for r in rows if r["id"] not in self._in_flight and self._attempts[r["id"]] < VARIANT_ATTEMPTS]
            self._in_flight |= {r["id"] for r in pending}

        if not pending:
            return

        def work() -> None:
            for row in pending:
                try:
                    self.new_variant(pipeline, catalog, engine, cliente_id, api_key_id, row)
                except Exception:
                    logger.exception("key_question_variant_failed")
                finally:
                    with self._variants_lock:
                        self._in_flight.discard(row["id"])

        threading.Thread(target=work, name="variantes", daemon=True).start()

    def new_variant(self, pipeline, catalog: Catalog, engine, cliente_id, api_key_id, row: dict) -> str:

        all_variants = key_variants(engine)
        mine = all_variants.get(row["id"], {})
        numero = max(mine, default=0) + 1

        if numero > MAX_VARIANTS:
            return "maximo"

        used = used_key_questions(engine, cliente_id, api_key_id)
        asked = [all_variants[pid][n] for pid, numbers in used.items() for n in numbers if n in all_variants.get(pid, {})]
        group = [catalog.by_id[c["chunk_id"]] for c in row["chunks"] if c["chunk_id"] in catalog.by_id]
        ids = [c["chunk_id"] for c in group]
        self._attempts[row["id"]] += 1

        if not group:
            return "sin_chunks"

        raw = pipeline.llm.chat(variant_messages(group, list(mine.values()), doc_name), json_format=QUESTION_SCHEMA).text
        question = parse_question(raw)
        reason = check_question(pipeline, question, ids)

        if reason == "ok":
            vector = pipeline.embed(question)

            if any(cosine(vector, pipeline.embed(text)) >= USED_SIMILARITY for text in [*asked, *mine.values()]):
                reason = "repetida"

        logger.info("key_question_variant", numero=numero, result=reason)

        if reason == "ok":
            add_key_variant(engine, row["id"], numero, question)
            self._attempts[row["id"]] = 0

        return reason

    def record_use(self, pipeline, catalog: Catalog, engine, cliente_id, api_key_id, pregunta_id, numero: int, consulta_id) -> None:

        if not record_key_question_use(engine, cliente_id, api_key_id, pregunta_id, numero, consulta_id):
            return

        _, needs = self.client_view(engine, cliente_id, api_key_id)
        self.ensure_variants(pipeline, catalog, engine, cliente_id, api_key_id, [r for r in needs if r["id"] == pregunta_id])

    def match_typed(self, pipeline, catalog: Catalog, engine, cliente_id, api_key_id, question: str, consulta_id) -> None:

        shown, _ = self.client_view(engine, cliente_id, api_key_id)

        if not shown:
            return

        vector = pipeline.embed(question)
        best = max(shown, key=lambda item: cosine(vector, pipeline.embed(item[2])))

        if cosine(vector, pipeline.embed(best[2])) >= TYPED_SIMILARITY:
            self.record_use(pipeline, catalog, engine, cliente_id, api_key_id, best[0]["id"], best[1], consulta_id)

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

            if reason != "ok":
                failed.append(entry)
                stored[seed] = Stored(id=None, semilla_chunk_id=seed, estado="fallida", recuperaciones=n, chunks=[])
                continue

            generated[seed] = entry | {"texto": question}
            stored[seed] = Stored(id=None, semilla_chunk_id=seed, estado="activa", recuperaciones=n, chunks=[c["chunk_id"] for c in group], texto=question)

        self._save(plan, generated, failed, loaded, catalog, engine)

        return {"llamadas": calls, "generadas": len(generated), "fallidas": len(failed), "ventana": len(plan.window)}


def after_query(state, pipeline, cliente_id, api_key_id, question: str, consulta_id, pregunta_id=None, numero=None) -> None:

    engine = getattr(state, "explore", None)

    if engine is None or cliente_id is None:
        return

    service = getattr(state, "key_questions", None)

    if service is None:
        service = KeyQuestions()
        state.key_questions = service

    catalog = shared_catalog(state, pipeline)

    def work() -> None:
        try:
            if pregunta_id is not None:
                service.record_use(pipeline, catalog, engine, cliente_id, api_key_id, pregunta_id, numero or 1, consulta_id)
            else:
                service.match_typed(pipeline, catalog, engine, cliente_id, api_key_id, question, consulta_id)
        except Exception:
            logger.exception("key_question_use_failed")

    threading.Thread(target=work, name="uso-pregunta-clave", daemon=True).start()


def describe(row: dict, catalog: Catalog, counts: Counter, full: bool = False, texto: str | None = None, numero: int = 1) -> dict:

    fragments = []

    for ref in row["chunks"]:
        chunk = catalog.by_id.get(ref["chunk_id"], {})
        item = {"chunk_id": ref["chunk_id"], "doc_id": ref["doc_id"], "n": int(chunk.get("chunk_index") or 0) + 1}

        if full:
            item |= {"texto": chunk.get("text", ""), "tablas": tables_of(chunk), "recuperaciones": counts.get(ref["chunk_id"], 0)}

        fragments.append(item)

    return {
        "id": str(row["id"]),
        "texto": texto or row["texto"] or "",
        "variante": numero,
        "fragmentos": fragments,
        "documentos": list(dict.fromkeys(ref["doc_id"] for ref in row["chunks"])),
        "recuperaciones": row["recuperaciones"],
    }
