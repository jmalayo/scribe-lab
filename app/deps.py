from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request

from app import ssm_keys
from app.auth import KeyStore
from shared.db import (
    build_explore_engine,
    build_history_engine,
    build_writer_engine,
    load_active_keys,
)
from shared.ingest import build_qdrant_client, get_embedder
from shared.llm import build_llm
from shared.pipeline import Pipeline, PipelineConfig, RouterConfig, http_grounder
from shared.router import RouteClassifier, Router
from shared.settings import settings
from shared.user_docs import UserIndex, owner_key


def build_router(config: RouterConfig) -> Router | None:

    if not config.enabled:
        return None

    classifier = RouteClassifier.load(config.model_path) if config.model_path else None
    fallback = RouteClassifier.load(config.fallback_model_path) if config.fallback_model_path else None

    for model in (classifier, fallback):
        if model is not None and model.embedding_model != settings.embedding_model:
            raise ValueError(
                f"el enrutador se entrenó con {model.embedding_model} y el embedder es {settings.embedding_model}"
            )

    return Router(classifier, tuple(config.active_routes), fallback, tuple(config.fallback_routes))


def build_pipeline() -> Pipeline:

    config = PipelineConfig.from_yaml(settings.pipeline_config_path)
    llm = build_llm(
        config.llm.provider,
        config.llm.model,
        max_tokens=config.llm.max_tokens,
        base_url=config.llm.base_url,
    )
    grounder = (
        http_grounder(settings.detector_url, settings.nli_url, config.grounding) if config.grounding.enabled else None
    )
    rewriter = None

    if config.memory.enabled:
        rewriter = build_llm(
            config.llm.provider,
            config.memory.model,
            max_tokens=config.memory.max_tokens,
            base_url=config.llm.base_url,
            repeat_penalty=None,
        )

    client = build_qdrant_client()
    pipeline = Pipeline(config, client, get_embedder(), llm, grounder, rewriter, build_router(config.router))
    pipeline.user_index = UserIndex(client, settings.user_collection)

    return pipeline


def build_key_store(engine) -> KeyStore:

    if settings.api_key_store == "ssm":
        return KeyStore(lambda: ssm_keys.load_active_keys(settings.api_keys_parameter))

    return KeyStore(lambda: load_active_keys(engine))


def startup(app: FastAPI) -> None:

    app.state.pipeline = build_pipeline()
    keys_in_db = settings.require_api_key and settings.api_key_store == "db"
    engine = build_writer_engine() if settings.query_log_enabled or keys_in_db else None
    app.state.writer_engine = engine
    app.state.query_log = engine if settings.query_log_enabled else None
    app.state.history = build_history_engine() if settings.query_log_enabled and settings.history_enabled else None
    app.state.explore = build_explore_engine() if settings.query_log_enabled and settings.history_enabled else None
    app.state.catalog = None
    app.state.key_questions = None
    app.state.api_keys = build_key_store(engine) if settings.require_api_key else None


def shutdown(app: FastAPI) -> None:

    for name in ("writer_engine", "history", "explore"):
        if getattr(app.state, name, None) is not None:
            getattr(app.state, name).dispose()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:

    startup(app)

    yield

    shutdown(app)


def get_pipeline(request: Request) -> Pipeline:

    return request.app.state.pipeline


PipelineDep = Annotated[Pipeline, Depends(get_pipeline)]


def request_owner(request: Request, cliente_id) -> str | None:

    return owner_key(cliente_id, getattr(request.state, "api_key_id", None)) if cliente_id else None
