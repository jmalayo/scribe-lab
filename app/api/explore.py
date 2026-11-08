from collections import Counter
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from sqlalchemy import Engine

from app.auth import require_api_key
from app.deps import PipelineDep
from app.schemas import (
    ExploreDocument,
    ExploreDocumentDetail,
    ExploreFolder,
    ExploreFragment,
    ExploreSummary,
    ExploreTopic,
    FolderName,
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
    delete_folder,
    delete_term,
    list_folders,
    list_user_summaries,
    list_vocabulary,
    remove_from_folder,
    rename_folder,
    retrieval_rows,
    update_term,
)
from shared.explore import Catalog
from shared.settings import settings
from shared.vocabulary import alnum_length, term_key

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])

DOCUMENT_NOT_FOUND = "No existe el documento."
FOLDER_NOT_FOUND = "No existe la carpeta."
TERM_NOT_FOUND = "No existe ese término en tu vocabulario."
UNAVAILABLE = "Explorar no está disponible en este despliegue."
WINDOW_DAYS = 30


def catalog(request: Request, pipeline: PipelineDep) -> Catalog:

    found = getattr(request.app.state, "catalog", None)

    if found is None:
        found = Catalog(pipeline.corpus_chunks(), pipeline.config.corpus_dir, settings.summaries_dir)
        request.app.state.catalog = found

    return found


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


def rows(engine: Engine | None) -> list[dict]:

    return retrieval_rows(engine, WINDOW_DAYS) if engine is not None else []


def counts(found: Catalog, engine: Engine | None) -> Counter:

    return found.counts(rows(engine))


def document_id(found: Catalog, nombre: str) -> str:

    doc_id = found.find(nombre)

    if doc_id is None:
        raise HTTPException(status_code=404, detail=DOCUMENT_NOT_FOUND)

    return doc_id


@router.get("/documentos", response_model=list[ExploreDocument])
def documents(found: CatalogDep, engine: EngineDep) -> list[dict]:

    return found.documents(counts(found, engine))


@router.get("/documentos/{nombre}", response_model=ExploreDocumentDetail)
def document(nombre: str, found: CatalogDep, engine: EngineDep) -> dict:

    doc_id = document_id(found, nombre)

    return {**found.document(doc_id, counts(found, engine)), "markdown": found.markdown(doc_id) or ""}


@router.get("/documentos/{nombre}/fragmentos", response_model=list[ExploreFragment])
def fragments(nombre: str, found: CatalogDep, engine: EngineDep) -> list[dict]:

    return found.fragments(document_id(found, nombre), counts(found, engine))


@router.get("/documentos/{nombre}/resumenes", response_model=list[ExploreSummary])
def summaries(nombre: str, request: Request, found: CatalogDep, engine: EngineDep, x_client_id: OptionalClient = None) -> list[dict]:

    doc_id = document_id(found, nombre)
    own = list_user_summaries(engine, x_client_id, key_id(request), doc_id) if engine is not None and x_client_id else []

    return found.summaries(doc_id) + own


@router.get("/temas", response_model=list[ExploreTopic])
def topics(
    request: Request,
    found: CatalogDep,
    engine: EngineDep,
    x_client_id: OptionalClient = None,
    limite: Annotated[int, Query(ge=1, le=50)] = 10,
) -> list[dict]:

    vocabulary = list_vocabulary(engine, x_client_id, key_id(request)) if engine is not None and x_client_id else []

    return found.topics(rows(engine), vocabulary, limite)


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
def add_document(carpeta_id: UUID, nombre: str, request: Request, found: CatalogDep, engine: WriteEngine, x_client_id: ClientId) -> Response:

    doc_id = document_id(found, nombre)

    return found_or_404(add_to_folder(engine, carpeta_id, x_client_id, key_id(request), doc_id), FOLDER_NOT_FOUND)


@router.delete("/carpetas/{carpeta_id}/documentos/{nombre}", status_code=204)
def remove_document(carpeta_id: UUID, nombre: str, request: Request, found: CatalogDep, engine: WriteEngine, x_client_id: ClientId) -> Response:

    doc_id = document_id(found, nombre)

    return found_or_404(remove_from_folder(engine, carpeta_id, x_client_id, key_id(request), doc_id), FOLDER_NOT_FOUND)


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
