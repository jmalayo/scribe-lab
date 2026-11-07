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
    count_request,
    load_records,
    match_shortcut,
    summary_request,
)
from shared.pipeline import PipelineResult
from shared.settings import settings
from shared.summaries import render, reviewed_summary

SUMMARY_ROUTE = "resumen_documento"
COUNT_ROUTE = "estadistica_corpus"


@lru_cache(maxsize=4)
def records(corpus_dir: str) -> list[dict]:

    return load_records(corpus_dir)


def session_turns(request: Request, sesion_id: UUID, cliente_id: UUID | None) -> list[dict] | None:

    engine = getattr(request.app.state, "history", None)

    if engine is None or cliente_id is None:
        return None

    found = get_session(engine, sesion_id, cliente_id, getattr(request.state, "api_key_id", None))

    return None if found is None else found["turnos"]


@lru_cache(maxsize=2)
def stats_index(corpus_dir: str, collection: str, client):

    from shared.corpus_stats import CorpusIndex
    from shared.ingest import load_corpus
    from shared.retrieval import fetch_all_chunks

    documents = {d.doc_id.split("/")[-1]: d.text for d in load_corpus(corpus_dir)}
    chunks = [{**c, "document": c["doc_id"].split("/")[-1]} for c in fetch_all_chunks(client, collection)]

    return CorpusIndex.build(documents, chunks)


def count_result(question: str, documents: list[str], pipeline) -> PipelineResult | None:

    from shared.corpus_stats import answer as stats_answer

    t0 = time.perf_counter()
    request = count_request(question, documents)

    if request is None or pipeline is None:
        return None

    index = stats_index(pipeline.config.corpus_dir, pipeline.config.collection, pipeline.client)

    return PipelineResult(
        answer=stats_answer(index, request).text,
        chunks=[],
        abstained=False,
        grounding=None,
        latencies_ms={"total": round((time.perf_counter() - t0) * 1000, 2)},
        route=COUNT_ROUTE,
        route_predicted=None,
        route_confidence=None,
        route_source="regla",
    )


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


def shortcut_result(
    request: Request, req: QueryRequest, cliente_id: UUID | None, corpus_dir: str, documents=None, embedder=None, pipeline=None
) -> PipelineResult | None:

    name = match_shortcut(req.question)

    if name is None:
        if documents is None:
            return None
        try:
            names = documents()
        except Exception:
            return None
        return summary_result(req.question, names) or count_result(req.question, names, pipeline)

    t0 = time.perf_counter()
    turns = session_turns(request, req.session_id, cliente_id) if req.session_id else None
    text = NEEDS_SESSION if turns is None else answer(name, turns, records(corpus_dir), embedder)[0]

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
