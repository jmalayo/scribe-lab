from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from sqlalchemy import Engine

from app.auth import require_api_key
from app.deps import PipelineDep
from app.followups import records
from app.schemas import FollowupResponse, SessionDetail, SessionRename, SessionSummary
from shared.db import get_session, list_sessions, update_session
from shared.followups import sources_markdown, state_markdown, table_markdown

router = APIRouter(prefix="/v1/sessions", dependencies=[Depends(require_api_key)])
logger = structlog.get_logger("app.sessions")

ClientId = Annotated[UUID, Header()]
NOT_FOUND = "No existe la sesión."


def history_engine(request: Request) -> Engine:

    engine = getattr(request.app.state, "history", None)

    if engine is None:
        raise HTTPException(status_code=503, detail="El historial no está disponible en este despliegue.")

    return engine


HistoryEngine = Annotated[Engine, Depends(history_engine)]


def key_id(request: Request) -> UUID | None:

    return getattr(request.state, "api_key_id", None)


@router.get("", response_model=list[SessionSummary])
def sessions(
    request: Request,
    engine: HistoryEngine,
    x_client_id: ClientId,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    before: datetime | None = None,
) -> list[dict]:

    return list_sessions(engine, x_client_id, key_id(request), limit, before)


@router.get("/{sesion_id}", response_model=SessionDetail)
def session(sesion_id: UUID, request: Request, engine: HistoryEngine, x_client_id: ClientId) -> dict:

    found = get_session(engine, sesion_id, x_client_id, key_id(request))

    if found is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND)

    return found


@router.patch("/{sesion_id}", status_code=204)
def rename(sesion_id: UUID, req: SessionRename, request: Request, engine: HistoryEngine, x_client_id: ClientId) -> Response:

    if not update_session(engine, sesion_id, x_client_id, key_id(request), {"titulo": req.titulo.strip()}):
        raise HTTPException(status_code=404, detail=NOT_FOUND)

    return Response(status_code=204)


@router.delete("/{sesion_id}", status_code=204)
def delete(sesion_id: UUID, request: Request, engine: HistoryEngine, x_client_id: ClientId) -> Response:

    if not update_session(engine, sesion_id, x_client_id, key_id(request), {"borrada_en": datetime.now(UTC)}):
        raise HTTPException(status_code=404, detail=NOT_FOUND)

    logger.info("session_deleted", sesion_id=str(sesion_id))

    return Response(status_code=204)


def owned_turns(engine: Engine, sesion_id: UUID, request: Request, x_client_id: UUID) -> list[dict]:

    found = get_session(engine, sesion_id, x_client_id, key_id(request))

    if found is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND)

    return found["turnos"]


def turn_citations(turns: list[dict], consulta_id: UUID) -> list[dict]:

    turn = next((t for t in turns if str(t["consulta_id"]) == str(consulta_id)), None)

    if turn is None:
        raise HTTPException(status_code=404, detail="No existe esa respuesta en la sesión.")

    return turn["citas"]


@router.get("/{sesion_id}/consultas/{consulta_id}/fuente", response_model=FollowupResponse)
def source(sesion_id: UUID, consulta_id: UUID, request: Request, engine: HistoryEngine, x_client_id: ClientId) -> dict:

    text, found = sources_markdown(turn_citations(owned_turns(engine, sesion_id, request, x_client_id), consulta_id))

    return {"tipo": "fuente", "markdown": text, "encontrado": found}


@router.get("/{sesion_id}/consultas/{consulta_id}/tabla", response_model=FollowupResponse)
def table(
    sesion_id: UUID, consulta_id: UUID, request: Request, engine: HistoryEngine, x_client_id: ClientId, pipeline: PipelineDep
) -> dict:

    turns = owned_turns(engine, sesion_id, request, x_client_id)
    citations = turn_citations(turns, consulta_id)
    question = next((t["pregunta"] for t in turns if str(t["consulta_id"]) == str(consulta_id)), "")
    text, found = table_markdown(citations, records(pipeline.config.corpus_dir), question, getattr(pipeline, "embedder", None))

    return {"tipo": "tabla", "markdown": text, "encontrado": found}


@router.get("/{sesion_id}/donde-quedamos", response_model=FollowupResponse)
def where_we_left(sesion_id: UUID, request: Request, engine: HistoryEngine, x_client_id: ClientId) -> dict:

    text, found = state_markdown(owned_turns(engine, sesion_id, request, x_client_id))

    return {"tipo": "estado", "markdown": text, "encontrado": found}
