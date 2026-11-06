import json
import time
import uuid

import structlog
from fastapi import Request

from app.schemas import QueryRequest
from shared.db import LATENCY_COLUMNS, insert_query
from shared.pipeline import Pipeline, PipelineResult

logger = structlog.get_logger("app.query_log")

STAGE_COLUMNS = LATENCY_COLUMNS
ORIGINS = ("usuario", "test")


def origin(request: Request) -> str:

    declared = (request.headers.get("x-origen") or "").strip().lower()

    if declared in ORIGINS:
        return declared

    return "usuario" if request.headers.get("x-client-id") else "test"


def start_record(
    request: Request,
    req: QueryRequest,
    pipeline: Pipeline,
    turno: int | None = None,
    session: dict | None = None,
) -> dict:

    record = {
        "row": {
            "id": uuid.uuid4(),
            "request_id": request.state.request_id,
            "api_key_id": getattr(request.state, "api_key_id", None),
            "sesion_id": req.session_id,
            "turno": turno,
            "reemplaza_id": req.reemplaza_consulta_id,
            "pregunta": req.question,
            "origen": origin(request),
            "pipeline_version": pipeline.config.pipeline_version,
            "prompt_version": pipeline.config.prompt_version,
        },
        "chunks": [],
        "session": session,
        "t0": time.perf_counter(),
    }
    request.state.query_record = record

    return record


def finish_success(record: dict, result: PipelineResult, score_key: str, suggestion: dict | None = None) -> None:

    record["suggestion"] = suggestion
    record["row"].update(
        {
            "estado": 200,
            "sugerencia": suggestion["ruta"] if suggestion else None,
            "pregunta_reescrita": result.rewritten_question,
            "respuesta": result.answer,
            "abstencion": result.abstained,
            "grounding_score": result.grounding.score if result.grounding else None,
            "oraciones_sin_respaldo": len(result.grounding.unsupported_sentences) if result.grounding else None,
            "tokens_entrada": result.tokens_in,
            "tokens_salida": result.tokens_out,
            "proveedor": result.provider,
            "modelo": result.model,
            "ruta": result.route,
            "ruta_predicha": result.route_predicted,
            "ruta_confianza": result.route_confidence,
            "ruta_origen": result.route_source,
            **{
                column: result.latencies_ms.get(stage)
                    for stage, column in STAGE_COLUMNS.items()
            },
        }
    )
    record["chunks"] = [
        {
            "consulta_id": record["row"]["id"],
            "posicion": position,
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "score": chunk.get(score_key),
            "texto": chunk.get("text"),
            "tablas": json.dumps([t["text_content"] for t in chunk.get("tables") or []], ensure_ascii=False),
        }
            for position, chunk in enumerate(result.chunks, start=1)
    ]


def finish_failure(record: dict, status: int, exc: Exception) -> None:

    record["row"].update(
        {
            "estado": status,
            "error": type(exc).__name__,
            "latencia_total_ms": round((time.perf_counter() - record["t0"]) * 1000, 2),
        }
    )


def save(engine, record: dict) -> bool:

    if engine is None:
        return False

    try:
        insert_query(engine, record["row"], record["chunks"], record.get("session"))
    except Exception as exc:
        logger.warning("query_log_failed", error=type(exc).__name__)
        return False

    return True
