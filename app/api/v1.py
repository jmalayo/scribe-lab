import time
from typing import Annotated
from uuid import UUID

import requests
import structlog
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    Header,
    HTTPException,
    Request,
    Response,
)
from fastapi.responses import JSONResponse

from app import followups, history, query_log
from app.auth import require_api_key
from app.deep_search import DEEP_ROUTE, deep_pipeline
from app.deps import PipelineDep, request_owner
from app.key_questions import after_query
from app.schemas import (
    Citation,
    DocumentSummary,
    FeedbackRequest,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    Usage,
)
from shared.db import accept_suggestion, insert_feedback
from shared.llm import LLMUnavailableError
from shared.settings import settings
from shared.suggestions import suggest
from shared.summaries import reviewed_summary

router = APIRouter()
logger = structlog.get_logger("app.query")


def _citations(chunks: list[dict], score_key: str) -> list[Citation]:

    return [
        Citation(
            chunk_id=c["chunk_id"],
            doc_id=c["doc_id"],
            chunk_index=c.get("chunk_index"),
            score=c.get(score_key),
            text=c["text"],
            tables=[t["text_content"] for t in c.get("tables") or []],
        )
        for c in chunks
    ]


def log_query(result, pipeline, history_turns: int) -> None:

    logger.info(
        "query",
        latencies_ms=result.latencies_ms,
        tokens_in=result.tokens_in,
        tokens_out=result.tokens_out,
        history_turns=history_turns,
        rewritten=result.rewritten_question is not None,
        route=result.route,
        route_predicted=result.route_predicted,
        route_confidence=result.route_confidence,
        abstained=result.abstained,
        chunk_ids=[c["chunk_id"] for c in result.chunks],
        provider=result.provider,
        model=result.model,
        pipeline_version=pipeline.config.pipeline_version,
        prompt_version=pipeline.config.prompt_version,
    )


def build_response(record: dict, result, pipeline) -> QueryResponse:

    return QueryResponse(
        consulta_id=record["row"]["id"],
        answer=result.answer,
        abstained=result.abstained,
        citations=_citations(result.chunks, pipeline.score_key),
        grounding=result.grounding,
        latency_ms=result.latencies_ms["total"],
        latencies_ms=result.latencies_ms,
        usage=Usage(tokens_in=result.tokens_in, tokens_out=result.tokens_out),
        provider=result.provider,
        model=result.model,
        pipeline_version=pipeline.config.pipeline_version,
        prompt_version=pipeline.config.prompt_version,
        rewritten_question=result.rewritten_question,
        route=result.route,
        route_confidence=result.route_confidence,
        answer_status=result.answer_status,
        suggestion=record.get("suggestion"),
    )


def suggestion_for(result, question: str, pipeline) -> dict | None:

    if result.route_predicted is None:
        return None

    try:
        documents = pipeline.documents()
    except Exception as exc:
        logger.warning("suggestion_documents_failed", error=type(exc).__name__)
        return None

    return suggest(result.route, result.route_predicted, result.route_confidence, question, documents)


@router.post("/v1/query", response_model=QueryResponse, dependencies=[Depends(require_api_key)])
def query(
    req: QueryRequest,
    pipeline: PipelineDep,
    request: Request,
    background: BackgroundTasks,
    x_client_id: Annotated[UUID | None, Header()] = None,
) -> QueryResponse:

    context = history.resolve(request, req, x_client_id)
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
    result = None if req.a_fondo else followups.shortcut_result(request, req, x_client_id, pipeline.config.corpus_dir, pipeline.documents, pipeline.embedder, pipeline)

    if req.a_fondo:
        result = deep_pipeline(pipeline).run(req.question, history=context["history"], owner=request_owner(request, x_client_id))
        result.route, result.route_source = DEEP_ROUTE, "boton"

    if result is None:
        if pipeline.llm.provider == "none":
            raise LLMUnavailableError("Este despliegue no tiene modelo de lenguaje configurado.")

        literal = {} if context.get("previous_sources", True) else {"rewrite": False}
        result = pipeline.run(req.question, top_k=req.top_k, history=context["history"], owner=request_owner(request, x_client_id), **literal)

    query_log.finish_success(record, result, pipeline.score_key, suggestion_for(result, req.question, pipeline))
    engine = getattr(request.app.state, "query_log", None)

    if context["stored"]:
        query_log.save(engine, record)
    else:
        background.add_task(query_log.save, engine, record)

    log_query(result, pipeline, len(context["history"]))

    return build_response(record, result, pipeline)


@router.post("/v1/feedback", status_code=204, dependencies=[Depends(require_api_key)])
def feedback(req: FeedbackRequest, request: Request) -> Response:

    engine = getattr(request.app.state, "query_log", None)

    if engine is None:
        raise HTTPException(status_code=503, detail="El registro de consultas no está activo en este despliegue.")

    insert_feedback(engine, {"consulta_id": req.consulta_id, "valor": req.valor, "comentario": req.comentario})
    logger.info("feedback", consulta_id=str(req.consulta_id), valor=req.valor)

    return Response(status_code=204)


@router.post("/v1/consultas/{consulta_id}/sugerencia/aceptar", status_code=204, dependencies=[Depends(require_api_key)])
def accept(consulta_id: UUID, request: Request) -> Response:

    engine = getattr(request.app.state, "history", None)

    if engine is None:
        raise HTTPException(status_code=503, detail="El historial no está disponible en este despliegue.")

    if not accept_suggestion(engine, consulta_id, getattr(request.state, "api_key_id", None)):
        raise HTTPException(status_code=404, detail="Esa respuesta no tiene una sugerencia.")

    logger.info("suggestion_accepted", consulta_id=str(consulta_id))

    return Response(status_code=204)


@router.get("/v1/resumenes/{documento}", response_model=DocumentSummary, dependencies=[Depends(require_api_key)])
def summary(documento: str) -> dict:

    text = reviewed_summary(settings.summaries_dir, documento)

    if text is None:
        raise HTTPException(status_code=404, detail=f"El resumen de {documento} todavía no está revisado.")

    return {"documento": documento, "markdown": text}


@router.post("/v1/retrieve", response_model=RetrieveResponse, dependencies=[Depends(require_api_key)])
def retrieve(
    req: RetrieveRequest,
    pipeline: PipelineDep,
    request: Request,
    x_client_id: Annotated[UUID | None, Header()] = None,
) -> RetrieveResponse:

    t0 = time.perf_counter()
    result = pipeline.retrieve(req.query, top_k=req.top_k, owner=request_owner(request, x_client_id))

    return RetrieveResponse(
        chunks=_citations(result.chunks, pipeline.score_key),
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        latencies_ms=result.latencies_ms,
        pipeline_version=pipeline.config.pipeline_version,
    )


@router.get("/health")
def health() -> dict:

    return {"status": "ok"}


def _http_ok(url: str) -> bool:

    try:
        return requests.get(f"{url}/health", timeout=5).ok
    except requests.RequestException:
        return False


@router.get("/ready")
def ready(pipeline: PipelineDep) -> JSONResponse:

    try:
        collection_ok = pipeline.client.collection_exists(pipeline.config.collection)
    except Exception:
        collection_ok = False

    health = getattr(pipeline.embedder, "health", None)
    checks = {
        "qdrant_collection": collection_ok,
        "embedder": health() if health else True,
        "llm": pipeline.llm.ping(),
    }

    if pipeline.config.grounding.enabled:
        checks["detector"] = _http_ok(settings.detector_url)
        checks["nli"] = _http_ok(settings.nli_url)

    ok = all(checks.values())

    return JSONResponse(status_code=200 if ok else 503, content={"status": "ready" if ok else "not_ready", "checks": checks})
