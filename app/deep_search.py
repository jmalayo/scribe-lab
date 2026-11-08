import requests
from fastapi import HTTPException

from shared.pipeline import Pipeline, RouterConfig
from shared.settings import settings

DEEP_TOP_K = 20
DEEP_POOL = 40
DEEP_ROUTE = "busqueda_a_fondo"
UNAVAILABLE = "La búsqueda a fondo necesita el servicio del reranker, que no está levantado en este despliegue."

_cache: dict[int, Pipeline] = {}


def reranker_ready() -> bool:

    try:
        return requests.get(f"{settings.reranker_url.rstrip('/')}/health", timeout=2).ok
    except requests.RequestException:
        return False


def deep_pipeline(pipeline: Pipeline) -> Pipeline:

    if settings.reranker_mode != "server" or not reranker_ready():
        raise HTTPException(status_code=503, detail=UNAVAILABLE)

    deep = _cache.get(id(pipeline))

    if deep is None:
        config = pipeline.config.model_copy(
            update={"reranker": True, "pool_size": DEEP_POOL, "top_k": DEEP_TOP_K, "router": RouterConfig()}
        )
        deep = Pipeline(config, pipeline.client, pipeline.embedder, pipeline.llm, pipeline.grounder, pipeline.rewriter, None)
        deep._bm25 = pipeline._bm25
        deep._documents = pipeline._documents
        deep.user_index = pipeline.user_index
        _cache[id(pipeline)] = deep

    return deep
