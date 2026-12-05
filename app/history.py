from uuid import UUID

import structlog
from fastapi import HTTPException, Request

from app.schemas import QueryRequest
from shared.db import session_context

logger = structlog.get_logger("app.history")

TITLE_CHARS = 60
CANNOT_EDIT = "Solo se puede editar la última pregunta de un chat guardado."


def title_for(question: str) -> str:

    text = " ".join(question.split())

    return text if len(text) <= TITLE_CHARS else text[: TITLE_CHARS - 1].rstrip() + "…"


def resolve(request: Request, req: QueryRequest, cliente_id: UUID | None) -> dict:

    body_history = [(turn.question, turn.answer) for turn in req.history]
    fallback = {
        "history": body_history,
        "turno": len(body_history) + 1 if req.session_id else None,
        "stored": False,
        "session": {"cliente_id": cliente_id, "titulo": title_for(req.question)} if req.session_id else None,
        "previous_sources": True,
    }
    engine = getattr(request.app.state, "history", None)
    replaces = req.reemplaza_consulta_id

    if engine is None or req.session_id is None or cliente_id is None:
        if replaces is not None:
            raise HTTPException(status_code=409, detail=CANNOT_EDIT)
        return fallback

    try:
        context = session_context(
            engine,
            req.session_id,
            cliente_id,
            getattr(request.state, "api_key_id", None),
            replaces=replaces,
        )
    except Exception as exc:
        logger.warning("history_read_failed", error=type(exc).__name__)
        if replaces is not None:
            raise HTTPException(status_code=503, detail="No se pudo leer el historial para editar la pregunta.") from exc
        return fallback

    if context is None:
        if replaces is not None:
            raise HTTPException(status_code=409, detail=CANNOT_EDIT)
        return fallback | {"stored": True}

    if not context["owned"]:
        raise HTTPException(status_code=404, detail="No existe la sesión.")

    if context["conflict"]:
        raise HTTPException(status_code=409, detail=CANNOT_EDIT)

    return {
        "history": context["history"],
        "turno": context["next_turno"],
        "stored": True,
        "session": fallback["session"],
        "previous_sources": context.get("previous_sources", True),
    }
