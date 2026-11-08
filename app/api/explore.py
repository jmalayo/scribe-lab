from collections import Counter
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from sqlalchemy import Engine

from app.auth import require_api_key
from app.deps import PipelineDep
from app.schemas import (
    ExploreDocument,
    ExploreDocumentDetail,
    ExploreFragment,
    ExploreSummary,
    ExploreTopic,
)
from shared.db import list_user_summaries, list_vocabulary, retrieval_rows
from shared.explore import Catalog
from shared.settings import settings

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])

DOCUMENT_NOT_FOUND = "No existe el documento."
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
