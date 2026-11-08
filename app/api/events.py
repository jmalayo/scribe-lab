import asyncio
import json
import threading
from collections.abc import Callable
from typing import Annotated
from uuid import UUID

import requests
import structlog
from fastapi import APIRouter, Depends, Header, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from qdrant_client.http.exceptions import ResponseHandlingException

from app import followups, history, query_log
from app.api.v1 import build_response, log_query, suggestion_for
from app.auth import require_api_key
from app.deep_search import DEEP_ROUTE, deep_pipeline
from app.deps import PipelineDep, request_owner
from app.key_questions import after_query
from app.schemas import QueryRequest
from shared.llm import LLMUnavailableError
from shared.pipeline import Pipeline, QueryCancelled

router = APIRouter()
logger = structlog.get_logger("app.events")

TOP_DOCUMENTS = 3

Emit = Callable[[str, dict], None]


def short_name(doc_id: str) -> str:

    return doc_id.rsplit("/", 1)[-1]


def top_documents(chunks: list[dict], score_key: str) -> list[dict]:

    documents: dict[str, dict] = {}

    for chunk in chunks:
        score = chunk.get(score_key) or 0.0
        entry = documents.setdefault(chunk["doc_id"], {"doc_id": chunk["doc_id"], "fragmentos": 0, "mejor_score": score})
        entry["fragmentos"] += 1
        entry["mejor_score"] = max(entry["mejor_score"], score)

    ranked = sorted(documents.values(), key=lambda d: d["mejor_score"], reverse=True)

    return [d | {"nombre": short_name(d["doc_id"]), "mejor_score": round(d["mejor_score"], 4)} for d in ranked]


def step_event(step: str, status: str, data: dict) -> dict:

    event = {"paso": step, "estado": status, "ms": data.get("ms")}

    if step == "busqueda" and status == "hecho":
        documents = top_documents(data["chunks"], data["score_key"])
        detail = {"fragmentos": len(data["chunks"]), "documentos": len(documents), "top": documents[:TOP_DOCUMENTS]}
    else:
        detail = {key: value for key, value in data.items() if key != "ms"}

    return event | {"detalle": detail}


def failure_status(exc: Exception) -> tuple[int, str]:

    if isinstance(exc, LLMUnavailableError):
        return 503, f"{exc} /v1/query no está disponible; /v1/retrieve sí funciona."

    if isinstance(exc, requests.HTTPError):
        return 502, "Un servicio interno respondió con error."

    if isinstance(exc, ResponseHandlingException | requests.RequestException):
        return 503, "Un servicio interno no está disponible."

    return 500, "Error interno."


def execute(
    pipeline: Pipeline,
    req: QueryRequest,
    record: dict,
    context: dict,
    engine,
    emit: Emit,
    cancelled: threading.Event,
    shortcut=None,
) -> None:

    emit("meta", {"consulta_id": str(record["row"]["id"]), "turno": record["row"]["turno"]})
    emit("paso", {"paso": "lectura", "estado": "hecho", "ms": None, "detalle": {"turnos_previos": len(context["history"])}})

    def on_step(step: str, status: str, data: dict) -> None:
        emit("paso", step_event(step, status, data))

    try:
        result = shortcut or pipeline.run(
            req.question,
            top_k=req.top_k,
            history=context["history"],
            **({} if context.get("previous_sources", True) else {"rewrite": False}),
            on_step=on_step,
            cancelled=cancelled.is_set,
            owner=context.get("owner"),
        )
    except QueryCancelled as exc:
        query_log.finish_failure(record, 499, exc)
        query_log.save(engine, record)
        logger.info("query_cancelled", stage="before_llm")
        return
    except Exception as exc:
        status, detail = failure_status(exc)
        logger.warning("query_events_failed", status=status, error=type(exc).__name__)
        query_log.finish_failure(record, status, exc)
        query_log.save(engine, record)
        emit("error", {"status": status, "detail": detail})
        return

    if req.a_fondo:
        result.route, result.route_source = DEEP_ROUTE, "boton"

    query_log.finish_success(record, result, pipeline.score_key, suggestion_for(result, req.question, pipeline))

    if cancelled.is_set():
        record["row"].update({"estado": 499, "error": "QueryCancelled"})
        logger.info("query_cancelled", stage="after_llm")

    if engine is not None:
        emit("paso", {"paso": "guardado", "estado": "en_curso", "ms": None, "detalle": {}})
        saved = query_log.save(engine, record)
        emit("paso", {"paso": "guardado", "estado": "hecho" if saved else "error", "ms": None, "detalle": {}})

    log_query(result, pipeline, len(context["history"]))
    emit("resultado", build_response(record, result, pipeline).model_dump(mode="json"))


def sse(event: str, data: dict) -> str:

    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/v1/query/events", dependencies=[Depends(require_api_key)])
async def query_events(
    req: QueryRequest,
    pipeline: PipelineDep,
    request: Request,
    x_client_id: Annotated[UUID | None, Header()] = None,
) -> StreamingResponse:

    context = await run_in_threadpool(history.resolve, request, req, x_client_id)
    context["owner"] = request_owner(request, x_client_id)
    record = query_log.start_record(request, req, pipeline, context["turno"], context["session"])
    after_query(
        request.app.state,
        pipeline,
        x_client_id,
        getattr(request.state, "api_key_id", None),
        req.question,
        record["row"]["id"],
        req.pregunta_clave_id,
        req.pregunta_clave_variante,
    )
    shortcut = None if req.a_fondo else await run_in_threadpool(followups.shortcut_result, request, req, x_client_id, pipeline.config.corpus_dir, pipeline.documents, pipeline.embedder, pipeline)

    if req.a_fondo:
        pipeline = deep_pipeline(pipeline)

    if shortcut is None and pipeline.llm.provider == "none":
        raise LLMUnavailableError("Este despliegue no tiene modelo de lenguaje configurado.")

    engine = getattr(request.app.state, "query_log", None)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cancelled = threading.Event()

    def emit(event: str, data: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (event, data))

    def work() -> None:
        try:
            execute(pipeline, req, record, context, engine, emit, cancelled, shortcut)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    async def stream():

        finished = False
        loop.run_in_executor(None, work)

        try:
            while (item := await queue.get()) is not None:
                yield sse(*item)
            finished = True
        finally:
            if not finished:
                cancelled.set()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
