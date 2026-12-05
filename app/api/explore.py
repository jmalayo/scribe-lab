import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from sqlalchemy import Engine

from app.auth import require_api_key
from app.deps import PipelineDep
from app.key_questions import KeyQuestions, check_question, describe, shared_catalog
from app.schemas import (
    DocumentUpload,
    ExploreDocument,
    ExploreDocumentDetail,
    ExploreFolder,
    ExploreFragment,
    ExploreSummary,
    ExploreSummaryItem,
    ExploreTopic,
    FolderName,
    GeneratedQuestion,
    KeyQuestion,
    KeyQuestionWindow,
    SummaryCreate,
    SummaryUpdate,
    VocabularyCreate,
    VocabularyTerm,
    VocabularyUpdate,
)
from shared.db import (
    AlreadyExists,
    LimitReached,
    add_to_folder,
    create_folder,
    create_term,
    create_user_document,
    create_user_summary,
    delete_folder,
    delete_term,
    delete_user_document,
    delete_user_summary,
    get_user_document,
    list_all_user_summaries,
    list_folders,
    list_user_documents,
    list_user_summaries,
    list_vocabulary,
    remove_from_folder,
    rename_folder,
    retrieval_rows,
    update_term,
    update_user_summary,
)
from shared.explore import Catalog, fragments_of, points, tables_of
from shared.key_questions import (
    MULTI_SCHEMA,
    document_messages,
    document_zones,
    parse_questions,
)
from shared.settings import settings
from shared.user_docs import (
    DOCUMENT_NAME_RE,
    MAX_BYTES,
    UserIndex,
    own_doc_id,
    owner_key,
    sha256,
)
from shared.vocabulary import Vocabulary, alnum_length, term_key

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])
logger = structlog.get_logger("app.explore")

DOCUMENT_NOT_FOUND = "No existe el documento."
FOLDER_NOT_FOUND = "No existe la carpeta."
TERM_NOT_FOUND = "No existe ese término en tu vocabulario."
SUMMARY_NOT_FOUND = "No existe ese resumen."
UNAVAILABLE = "Explorar no está disponible en este despliegue."
WINDOW_DAYS = 30
DOCUMENT_REQUESTS_PER_HOUR = 5


class HourlyLimiter:

    def __init__(self, limit: int):

        self.limit = limit
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:

        now = time.monotonic()

        with self._lock:
            recent = [t for t in self._hits.get(key, []) if now - t < 3600]

            if len(recent) >= self.limit:
                self._hits[key] = recent
                return False

            self._hits[key] = [*recent, now]

        return True


DOCUMENT_LIMITER = HourlyLimiter(DOCUMENT_REQUESTS_PER_HOUR)


def catalog(request: Request, pipeline: PipelineDep) -> Catalog:

    return shared_catalog(request.app.state, pipeline)


def explore_engine(request: Request) -> Engine | None:

    return getattr(request.app.state, "explore", None)


CatalogDep = Annotated[Catalog, Depends(catalog)]
EngineDep = Annotated[Engine | None, Depends(explore_engine)]
OptionalClient = Annotated[UUID | None, Header()]
ClientId = Annotated[UUID, Header()]


def required_engine(engine: EngineDep) -> Engine:

    if engine is None:
        raise HTTPException(status_code=503, detail=UNAVAILABLE)

    return engine


WriteEngine = Annotated[Engine, Depends(required_engine)]


def conflict(exc: Exception) -> HTTPException:

    return HTTPException(status_code=409, detail=str(exc))


def found_or_404(ok: bool, detail: str) -> Response:

    if not ok:
        raise HTTPException(status_code=404, detail=detail)

    return Response(status_code=204)


def key_id(request: Request) -> UUID | None:

    return getattr(request.state, "api_key_id", None)


@dataclass
class Viewer:
    engine: Engine | None
    cliente_id: UUID | None
    api_key_id: UUID | None
    index: UserIndex | None

    @property
    def owner(self) -> str | None:

        return owner_key(self.cliente_id, self.api_key_id) if self.cliente_id else None

    @property
    def identified(self) -> bool:

        return self.engine is not None and self.cliente_id is not None

    def documents(self) -> list[dict]:

        return list_user_documents(self.engine, self.cliente_id, self.api_key_id) if self.identified else []

    def chunks(self, doc_id: str | None = None) -> list[dict]:

        if not self.identified or self.index is None:
            return []

        found = self.index.chunks(self.owner)

        return found if doc_id is None else [c for c in found if c.get("doc_id") == doc_id]


def user_index(request: Request) -> UserIndex | None:

    return getattr(getattr(request.app.state, "pipeline", None), "user_index", None)


def viewer(request: Request, engine: EngineDep, x_client_id: OptionalClient = None) -> Viewer:

    return Viewer(engine, x_client_id, key_id(request), user_index(request))


ViewerDep = Annotated[Viewer, Depends(viewer)]


@dataclass
class Located:
    doc_id: str
    own: dict | None


def rows(engine: Engine | None) -> list[dict]:

    return retrieval_rows(engine, WINDOW_DAYS) if engine is not None else []


def counts(found: Catalog, who: Viewer) -> Counter:

    return found.counts(rows(who.engine), who.chunks())


def locate(found: Catalog, who: Viewer, nombre: str) -> Located:

    doc_id = found.find(nombre)

    if doc_id is not None:
        return Located(doc_id, None)

    own = get_user_document(who.engine, who.cliente_id, who.api_key_id, nombre) if who.identified else None

    if own is None:
        raise HTTPException(status_code=404, detail=DOCUMENT_NOT_FOUND)

    return Located(own["doc_id"], own)


def own_summaries(who: Viewer, doc_id: str) -> list[dict]:

    return list_user_summaries(who.engine, who.cliente_id, who.api_key_id, doc_id) if who.identified else []


@router.get("/documentos", response_model=list[ExploreDocument])
def documents(found: CatalogDep, who: ViewerDep) -> list[dict]:

    counted = counts(found, who)
    own = who.chunks()
    items = found.documents(counted) + [
        found.own_document(row, [c for c in own if c.get("doc_id") == row["doc_id"]], counted) for row in who.documents()
    ]

    return sorted(items, key=lambda d: (-d["recuperaciones"], d["nombre"]))


@router.post("/documentos", response_model=ExploreDocument, status_code=201)
def upload(body: DocumentUpload, found: CatalogDep, pipeline: PipelineDep, engine: WriteEngine, who: ViewerDep, x_client_id: ClientId) -> dict:

    nombre = body.nombre.strip()
    markdown = body.markdown.replace("\r\n", "\n").strip()

    if not DOCUMENT_NAME_RE.match(nombre):
        raise HTTPException(status_code=422, detail="El nombre debe terminar en .md y usar solo letras, números, puntos, guiones o guiones bajos.")

    if len(markdown.encode("utf-8")) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="El documento supera los 2 MB.")

    if not alnum_length(markdown):
        raise HTTPException(status_code=422, detail="El documento está vacío.")

    if found.find(nombre) is not None:
        raise HTTPException(status_code=409, detail="Ya hay un documento del corpus con ese nombre.")

    if who.index is None:
        raise HTTPException(status_code=503, detail=UNAVAILABLE)

    values = {"nombre": nombre, "markdown": markdown, "palabras": len(markdown.split()), "sha256": sha256(markdown)}

    try:
        row = create_user_document(engine, x_client_id, who.api_key_id, values, lambda row_id: own_doc_id(row_id, nombre))
    except (AlreadyExists, LimitReached) as exc:
        raise conflict(exc) from exc

    config = pipeline.config
    index_config = {
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_model": settings.embedding_model,
        "embedding_revision": settings.embedding_revision,
    }

    try:
        who.index.add(who.owner, row["doc_id"], markdown, config.chunk_size, config.chunk_overlap, index_config)
    except Exception:
        who.index.delete(who.owner, row["doc_id"])
        delete_user_document(engine, x_client_id, who.api_key_id, row["doc_id"])
        logger.exception("own_document_index_failed")
        raise HTTPException(status_code=503, detail="No se pudo indexar el documento; inténtalo de nuevo.") from None

    logger.info("own_document_uploaded", palabras=values["palabras"])

    return found.own_document(row, who.chunks(row["doc_id"]), Counter())


@router.delete("/documentos/{nombre}", status_code=204)
def remove_own_document(nombre: str, found: CatalogDep, engine: WriteEngine, who: ViewerDep, x_client_id: ClientId) -> Response:

    if found.find(nombre) is not None:
        raise HTTPException(status_code=403, detail="Los documentos del corpus no se pueden borrar.")

    own = get_user_document(engine, x_client_id, who.api_key_id, nombre)

    if own is None:
        raise HTTPException(status_code=404, detail=DOCUMENT_NOT_FOUND)

    if who.index is not None:
        who.index.delete(who.owner, own["doc_id"])

    delete_user_document(engine, x_client_id, who.api_key_id, own["doc_id"])

    return Response(status_code=204)


@router.get("/documentos/{nombre}", response_model=ExploreDocumentDetail)
def document(nombre: str, found: CatalogDep, who: ViewerDep) -> dict:

    place = locate(found, who, nombre)
    counted = counts(found, who)

    if place.own is not None:
        return {**found.own_document(place.own, who.chunks(place.doc_id), counted), "markdown": place.own["markdown"]}

    return {**found.document(place.doc_id, counted), "markdown": found.markdown(place.doc_id) or ""}


@router.get("/documentos/{nombre}/fragmentos", response_model=list[ExploreFragment])
def fragments(nombre: str, found: CatalogDep, who: ViewerDep) -> list[dict]:

    place = locate(found, who, nombre)
    counted = counts(found, who)

    if place.own is not None:
        return fragments_of(who.chunks(place.doc_id), counted)

    return found.fragments(place.doc_id, counted)


@router.get("/documentos/{nombre}/resumenes", response_model=list[ExploreSummary])
def summaries(nombre: str, found: CatalogDep, who: ViewerDep) -> list[dict]:

    place = locate(found, who, nombre)
    system = [] if place.own is not None else found.summaries(place.doc_id)

    return system + own_summaries(who, place.doc_id)


@router.get("/resumenes", response_model=list[ExploreSummaryItem])
def all_summaries(found: CatalogDep, who: ViewerDep) -> list[dict]:

    system = [s | {"doc_id": doc_id} for doc_id in found.by_document for s in found.summaries(doc_id)]
    own = list_all_user_summaries(who.engine, who.cliente_id, who.api_key_id) if who.identified else []
    names = {row["doc_id"] for row in who.documents()} | set(found.by_document)

    return [
        {"id": s["id"], "doc_id": s["doc_id"], "titulo": s["titulo"], "puntos": points(s["markdown"]), "propio": s["propio"]}
        for s in [*own, *system]
        if s["doc_id"] in names
    ]


@router.post("/documentos/{nombre}/resumenes", response_model=ExploreSummary, status_code=201)
def new_summary(nombre: str, body: SummaryCreate, found: CatalogDep, engine: WriteEngine, who: ViewerDep, x_client_id: ClientId) -> dict:

    place = locate(found, who, nombre)
    values = {"doc_id": place.doc_id, "titulo": body.titulo.strip(), "markdown": body.markdown.strip()}

    try:
        return create_user_summary(engine, x_client_id, who.api_key_id, values)
    except LimitReached as exc:
        raise conflict(exc) from exc


@router.patch("/resumenes/{resumen_id}", response_model=ExploreSummary)
def edit_summary(resumen_id: UUID, body: SummaryUpdate, request: Request, engine: WriteEngine, x_client_id: ClientId) -> dict:

    values = {k: v.strip() for k, v in body.model_dump(exclude_none=True).items()}

    if not values:
        raise HTTPException(status_code=422, detail="No hay cambios.")

    updated = update_user_summary(engine, resumen_id, x_client_id, key_id(request), values)

    if updated is None:
        raise HTTPException(status_code=404, detail=SUMMARY_NOT_FOUND)

    return updated


@router.delete("/resumenes/{resumen_id}", status_code=204)
def remove_summary(resumen_id: UUID, request: Request, engine: WriteEngine, x_client_id: ClientId) -> Response:

    return found_or_404(delete_user_summary(engine, resumen_id, x_client_id, key_id(request)), SUMMARY_NOT_FOUND)


@router.get("/temas", response_model=list[ExploreTopic])
def topics(found: CatalogDep, who: ViewerDep, limite: Annotated[int, Query(ge=1, le=50)] = 10) -> list[dict]:

    vocabulary = list_vocabulary(who.engine, who.cliente_id, who.api_key_id) if who.identified else []

    return found.topics(rows(who.engine), vocabulary, limite, who.chunks())


@router.get("/carpetas", response_model=list[ExploreFolder])
def folders(request: Request, engine: WriteEngine, x_client_id: ClientId) -> list[dict]:

    return list_folders(engine, x_client_id, key_id(request))


@router.post("/carpetas", response_model=ExploreFolder, status_code=201)
def new_folder(body: FolderName, request: Request, engine: WriteEngine, x_client_id: ClientId) -> dict:

    try:
        return create_folder(engine, x_client_id, key_id(request), body.nombre.strip())
    except (AlreadyExists, LimitReached) as exc:
        raise conflict(exc) from exc


@router.patch("/carpetas/{carpeta_id}", status_code=204)
def rename(carpeta_id: UUID, body: FolderName, request: Request, engine: WriteEngine, x_client_id: ClientId) -> Response:

    try:
        ok = rename_folder(engine, carpeta_id, x_client_id, key_id(request), body.nombre.strip())
    except AlreadyExists as exc:
        raise conflict(exc) from exc

    return found_or_404(ok, FOLDER_NOT_FOUND)


@router.delete("/carpetas/{carpeta_id}", status_code=204)
def remove_folder(carpeta_id: UUID, request: Request, engine: WriteEngine, x_client_id: ClientId) -> Response:

    return found_or_404(delete_folder(engine, carpeta_id, x_client_id, key_id(request)), FOLDER_NOT_FOUND)


@router.put("/carpetas/{carpeta_id}/documentos/{nombre}", status_code=204)
def add_document(carpeta_id: UUID, nombre: str, found: CatalogDep, engine: WriteEngine, who: ViewerDep, x_client_id: ClientId) -> Response:

    doc_id = locate(found, who, nombre).doc_id

    return found_or_404(add_to_folder(engine, carpeta_id, x_client_id, who.api_key_id, doc_id), FOLDER_NOT_FOUND)


@router.delete("/carpetas/{carpeta_id}/documentos/{nombre}", status_code=204)
def remove_document(carpeta_id: UUID, nombre: str, found: CatalogDep, engine: WriteEngine, who: ViewerDep, x_client_id: ClientId) -> Response:

    doc_id = locate(found, who, nombre).doc_id

    return found_or_404(remove_from_folder(engine, carpeta_id, x_client_id, who.api_key_id, doc_id), FOLDER_NOT_FOUND)


@router.get("/vocabulario", response_model=list[VocabularyTerm])
def vocabulary(request: Request, engine: WriteEngine, x_client_id: ClientId) -> list[dict]:

    return list_vocabulary(engine, x_client_id, key_id(request))


@router.post("/vocabulario", response_model=VocabularyTerm, status_code=201)
def new_term(body: VocabularyCreate, request: Request, engine: WriteEngine, x_client_id: ClientId) -> dict:

    termino = body.termino.strip()
    values = {"termino": termino, "clave": term_key(termino), "concepto": (body.concepto or "").strip() or None, "accion": body.accion}

    if not alnum_length(values["clave"]):
        raise HTTPException(status_code=422, detail="El término no tiene letras ni números.")

    try:
        return create_term(engine, x_client_id, key_id(request), values)
    except (AlreadyExists, LimitReached) as exc:
        raise conflict(exc) from exc


@router.patch("/vocabulario/{termino_id}", response_model=VocabularyTerm)
def edit_term(termino_id: UUID, body: VocabularyUpdate, request: Request, engine: WriteEngine, x_client_id: ClientId) -> dict:

    values = {}

    if body.termino is not None:
        if not alnum_length(body.termino):
            raise HTTPException(status_code=422, detail="El término no tiene letras ni números.")

        values |= {"termino": body.termino.strip(), "clave": term_key(body.termino)}

    if "concepto" in body.model_fields_set:
        values["concepto"] = (body.concepto or "").strip() or None

    if body.accion is not None:
        values["accion"] = body.accion

    if not values:
        raise HTTPException(status_code=422, detail="No hay cambios.")

    try:
        updated = update_term(engine, termino_id, x_client_id, key_id(request), values)
    except AlreadyExists as exc:
        raise conflict(exc) from exc

    if updated is None:
        raise HTTPException(status_code=404, detail=TERM_NOT_FOUND)

    return updated


@router.delete("/vocabulario/{termino_id}", status_code=204)
def remove_term(termino_id: UUID, request: Request, engine: WriteEngine, x_client_id: ClientId) -> Response:

    return found_or_404(delete_term(engine, termino_id, x_client_id, key_id(request)), TERM_NOT_FOUND)


def key_questions(request: Request) -> KeyQuestions:

    found = getattr(request.app.state, "key_questions", None)

    if found is None:
        found = KeyQuestions()
        request.app.state.key_questions = found

    return found


KeyQuestionsDep = Annotated[KeyQuestions, Depends(key_questions)]


@router.get("/preguntas-clave", response_model=KeyQuestionWindow)
def key_question_window(found: CatalogDep, pipeline: PipelineDep, service: KeyQuestionsDep, who: ViewerDep) -> dict:

    if who.engine is None:
        return {"preguntas": [], "actualizando": False, "reformulando": False}

    updating = service.check(pipeline, found, who.engine)

    if who.cliente_id is None:
        return {"preguntas": [describe(row, found, Counter()) for row in service.active(who.engine)], "actualizando": updating}

    shown, needs = service.client_view(who.engine, who.cliente_id, who.api_key_id)

    if needs:
        service.ensure_variants(pipeline, found, who.engine, who.cliente_id, who.api_key_id, needs)

    reformulating = bool(needs) or service.reformulating

    return {
        "preguntas": [describe(row, found, Counter(), texto=texto, numero=numero) for row, numero, texto in shown],
        "actualizando": updating or reformulating,
        "reformulando": reformulating,
    }


@router.get("/preguntas-clave/{pregunta_id}", response_model=KeyQuestion)
def key_question(pregunta_id: UUID, found: CatalogDep, service: KeyQuestionsDep, who: ViewerDep, engine: WriteEngine) -> dict:

    if who.cliente_id is not None:
        shown = [(row, numero, texto) for row, numero, texto in service.client_view(engine, who.cliente_id, who.api_key_id)[0]]
    else:
        shown = [(row, 1, None) for row in service.active(engine)]

    match = next((item for item in shown if item[0]["id"] == pregunta_id), None)

    if match is None:
        raise HTTPException(status_code=404, detail="No existe esa pregunta clave.")

    row, numero, texto = match

    return describe(row, found, counts(found, who), full=True, texto=texto, numero=numero)


@router.post("/documentos/{nombre}/preguntas", response_model=list[GeneratedQuestion])
def generate_for_document(nombre: str, found: CatalogDep, pipeline: PipelineDep, who: ViewerDep, x_client_id: ClientId) -> list[dict]:

    place = locate(found, who, nombre)

    if not DOCUMENT_LIMITER.allow(who.owner):
        raise HTTPException(status_code=429, detail="Puedes generar preguntas 5 veces por hora.")

    chunks = who.chunks(place.doc_id) if place.own is not None else found.by_document.get(place.doc_id, [])
    vocabulary = found.vocabulary if place.own is None else Vocabulary.build(chunks)
    zones = document_zones(chunks, vocabulary)

    if not zones:
        return []

    raw = pipeline.llm.chat(document_messages(zones, nombre), json_format=MULTI_SCHEMA).text
    owner = who.owner if place.own is not None else None
    result = []

    for question, zone in zip(parse_questions(raw), zones, strict=False):
        ids = [c["chunk_id"] for c in zone]
        reason = check_question(pipeline, question, ids, owner)
        logger.info("document_question", result=reason)

        if reason == "ok":
            result.append(
                {
                    "texto": question,
                    "fragmentos": [
                        {
                            "chunk_id": c["chunk_id"],
                            "doc_id": c["doc_id"],
                            "n": int(c.get("chunk_index") or 0) + 1,
                            "texto": c.get("text", ""),
                            "tablas": tables_of(c),
                        }
                        for c in zone
                    ],
                    "documentos": [place.doc_id],
                }
            )

    return result
