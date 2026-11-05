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

from app import history, query_log
from app.auth import require_api_key
from app.deps import PipelineDep
from app.schemas import (
    Citation,
    FeedbackRequest,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    Usage,
)
from shared.db import insert_feedback
from shared.llm import LLMUnavailableError
from shared.settings import settings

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
    )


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

    if pipeline.llm.provider == "none":
        raise LLMUnavailableError("Este despliegue no tiene modelo de lenguaje configurado.")

    result = pipeline.run(req.question, top_k=req.top_k, history=context["history"])

    query_log.finish_success(record, result, pipeline.score_key)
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


@router.post("/v1/retrieve", response_model=RetrieveResponse, dependencies=[Depends(require_api_key)])
def retrieve(req: RetrieveRequest, pipeline: PipelineDep) -> RetrieveResponse:

    t0 = time.perf_counter()
    result = pipeline.retrieve(req.query, top_k=req.top_k)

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
