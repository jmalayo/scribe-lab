import time
from functools import lru_cache
from uuid import UUID

from fastapi import Request

from app.schemas import QueryRequest
from shared.db import get_session
from shared.followups import (
    NEEDS_SESSION,
    ROUTE_PREFIX,
    answer,
    load_records,
    match_shortcut,
    summary_request,
)
from shared.pipeline import PipelineResult
from shared.settings import settings
from shared.summaries import render, reviewed_summary

SUMMARY_ROUTE = "resumen_documento"


@lru_cache(maxsize=4)
def records(corpus_dir: str) -> list[dict]:

    return load_records(corpus_dir)


def session_turns(request: Request, sesion_id: UUID, cliente_id: UUID | None) -> list[dict] | None:

    engine = getattr(request.app.state, "history", None)

    if engine is None or cliente_id is None:
        return None

    found = get_session(engine, sesion_id, cliente_id, getattr(request.state, "api_key_id", None))

    return None if found is None else found["turnos"]


def summary_result(question: str, documents: list[str]) -> PipelineResult | None:

    t0 = time.perf_counter()
    document = summary_request(question, documents)
    text = reviewed_summary(settings.summaries_dir, document) if document else None

    if text is None:
        return None

    return PipelineResult(
        answer=render(document, text),
        chunks=[],
        abstained=False,
        grounding=None,
        latencies_ms={"total": round((time.perf_counter() - t0) * 1000, 2)},
        route=SUMMARY_ROUTE,
        route_predicted=None,
        route_confidence=None,
        route_source="regla",
    )


def shortcut_result(request: Request, req: QueryRequest, cliente_id: UUID | None, corpus_dir: str, documents=None) -> PipelineResult | None:

    name = match_shortcut(req.question)

    if name is None:
        if documents is None:
            return None
        try:
            names = documents()
        except Exception:
            return None
        return summary_result(req.question, names)

    t0 = time.perf_counter()
    turns = session_turns(request, req.session_id, cliente_id) if req.session_id else None
    text = NEEDS_SESSION if turns is None else answer(name, turns, records(corpus_dir))[0]

    return PipelineResult(
        answer=text,
        chunks=[],
        abstained=False,
        grounding=None,
        latencies_ms={"total": round((time.perf_counter() - t0) * 1000, 2)},
        route=f"{ROUTE_PREFIX}{name}",
        route_predicted=None,
        route_confidence=None,
        route_source="atajo",
    )
