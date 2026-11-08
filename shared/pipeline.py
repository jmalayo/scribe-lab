from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import requests
from pydantic import BaseModel

from shared.answers import SCHEMAS, parse_structured, render
from shared.eval.grounding import GroundingResult, should_abstain
from shared.llm import LLMClient
from shared.memory import build_messages, format_history, parse_rewrite
from shared.prompts import (
    ABSTENTION_ANSWER,
    ANSWER_PROMPTS,
    REWRITE_PROMPTS,
    STRUCTURED_PROMPTS,
    V1_ABSTENTION,
    build_context_text,
    chunk_block,
    with_history,
)
from shared.retrieval import (
    BM25Index,
    dense_search_vector,
    fetch_all_chunks,
    reciprocal_rank_fusion,
)
from shared.router import (
    FIXED_ROUTES,
    RouteDecision,
    Router,
    courtesy_kind,
    fixed_answer,
)
from shared.tracing import document_attributes, set_attributes, span

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

class LLMConfig(BaseModel):
    provider: Literal["ollama", "bedrock", "none"] = "ollama"
    model: str = "llama3.2:3b"
    max_tokens: int = 500
    base_url: str | None = None

class AbstentionConfig(BaseModel):
    enabled: bool = False
    min_score: float | None = None

class GroundingConfig(BaseModel):
    enabled: bool = False
    threshold: float = 0.5
    entailment_threshold: float = 0.5
    contradiction_threshold: float = 0.5

class MemoryConfig(BaseModel):
    enabled: bool = False
    model: str = "llama3.2:3b"
    max_tokens: int = 120
    prompt_version: str = "v2"
    rrf_k: int = 60
    answer_history: bool = False
    reuse_sources: int = 0

class RouterConfig(BaseModel):
    enabled: bool = False
    model_path: str | None = None
    active_routes: list[str] = []
    fallback_model_path: str | None = None
    fallback_routes: list[str] = []

class PipelineConfig(BaseModel):
    pipeline_version: str
    collection: str
    corpus_dir: str
    chunk_size: int
    chunk_overlap: int
    method: Literal["dense", "bm25", "hybrid_rrf"] = "dense"
    reranker: bool = False
    pool_size: int = 20
    top_k: int = 10
    prompt_version: str = "v1"
    llm: LLMConfig = LLMConfig()
    abstention: AbstentionConfig = AbstentionConfig()
    grounding: GroundingConfig = GroundingConfig()
    memory: MemoryConfig = MemoryConfig()
    router: RouterConfig = RouterConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:

        import yaml

        return cls.model_validate(
            yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        )

@dataclass
class PipelineResult:
    answer: str
    chunks: list[dict]
    abstained: bool
    grounding: GroundingResult | None
    latencies_ms: dict[str, float]
    tokens_in: int | None = None
    tokens_out: int | None = None
    provider: str | None = None
    model: str | None = None
    rewritten_question: str | None = None
    route: str | None = None
    route_predicted: str | None = None
    route_confidence: float | None = None
    route_source: str | None = None
    answer_status: str | None = None

@dataclass
class RetrievalResult:
    chunks: list[dict]
    latencies_ms: dict[str, float] = field(default_factory=dict)

class Grounder(Protocol):

    def __call__(self, question: str, answer: str, chunks: list[str]) -> GroundingResult: ...

def http_grounder(detector_url: str, nli_url: str, config: GroundingConfig) -> Grounder:

    from shared.eval.grounding import (
        detect_tokens,
        ground_answer,
        nli_http_predictor,
        nli_scores,
        split_sentences,
    )

    predict = nli_http_predictor(nli_url)

    def ground(question: str, answer: str, chunks: list[str]) -> GroundingResult:

        tokens = detect_tokens(detector_url, chunks, question, answer)
        nli = nli_scores(split_sentences(answer), chunks, predict)

        result = ground_answer(
            answer=answer,
            chunks=chunks,
            question=question,
            tokens=tokens,
            nli=nli,
            threshold=config.threshold,
            entailment_threshold=config.entailment_threshold,
            contradiction_threshold=config.contradiction_threshold,
        )

        return GroundingResult.model_validate(result)

    return ground


StepCallback = Callable[[str, str, dict], None]


class QueryCancelled(Exception):
    pass


def _no_step(step: str, status: str, data: dict) -> None:

    return None


def add_previous_sources(chunks: list[dict], previous: Sequence[dict], limit: int) -> list[dict]:

    if not limit or not previous:
        return chunks

    seen = {c["chunk_id"] for c in chunks}
    extra = [c for c in previous if c["chunk_id"] not in seen][:limit]

    return [*chunks, *extra]

def _add_latencies(first: dict[str, float], second: dict[str, float]) -> dict[str, float]:

    latencies = dict(first)

    for stage, ms in second.items():
        latencies[stage] = round(latencies.get(stage, 0.0) + ms, 2)

    return latencies


def _get_time_ms(t0: float) -> float:

    return round((time.perf_counter() - t0) * 1000, 2)

class Pipeline:

    def __init__(
        self,
        config: PipelineConfig,
        client: QdrantClient,
        embedder,
        llm: LLMClient,
        grounder: Grounder | None = None,
        rewriter: LLMClient | None = None,
        router: Router | None = None,
    ):
        if config.prompt_version not in ANSWER_PROMPTS:
            raise ValueError(f"prompt_version desconocida: {config.prompt_version}")

        if config.abstention.enabled and config.abstention.min_score is None:
            raise ValueError("abstention.enabled requiere abstention.min_score")

        if config.grounding.enabled and grounder is None:
            raise ValueError("grounding.enabled requiere un grounder")

        if config.memory.enabled and rewriter is None:
            raise ValueError("memory.enabled requiere un rewriter")

        if config.router.enabled and router is None:
            raise ValueError("router.enabled requiere un router")

        if config.memory.prompt_version not in REWRITE_PROMPTS:
            raise ValueError(f"memory.prompt_version desconocida: {config.memory.prompt_version}")

        self.config = config
        self.client = client
        self.embedder = embedder
        self.llm = llm
        self.grounder = grounder
        self.rewriter = rewriter
        self.router = router if config.router.enabled else None
        self._bm25: BM25Index | None = None
        self._documents: list[str] | None = None
        self.user_index = None

    @property
    def score_key(self) -> str:

        if self.config.reranker:
            return "rerank_score"

        return "rrf_score" if self.config.method == "hybrid_rrf" else "score"

    def _bm25_index(self) -> BM25Index:

        if self._bm25 is None:
            self._bm25 = BM25Index(fetch_all_chunks(self.client, self.config.collection))

        return self._bm25

    def corpus_chunks(self) -> list[dict]:

        return self._bm25_index().chunks

    def documents(self) -> list[str]:

        if self._documents is None:
            names = {c["doc_id"].rsplit("/", 1)[-1] for c in fetch_all_chunks(self.client, self.config.collection)}
            self._documents = sorted(names)

        return self._documents

    def embed(self, question: str) -> list[float]:

        with span("embedding", "EMBEDDING"):
            return self.embedder.encode(question, normalize_embeddings=True).tolist()

    def _dense(self, vector: list[float], pool: int, owner: str | None) -> list[dict]:

        found = dense_search_vector(self.client, self.config.collection, vector, pool)

        if owner and self.user_index is not None:
            found = sorted(found + self.user_index.search(owner, vector, pool), key=lambda c: -c["score"])[:pool]

        return found

    def _sparse(self, question: str, pool: int, owner: str | None) -> list[dict]:

        index = self.user_index.bm25(owner, self.corpus_chunks()) if owner and self.user_index is not None else None

        return (index or self._bm25_index()).search(question, pool)

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        vector: list[float] | None = None,
        owner: str | None = None,
    ) -> RetrievalResult:

        k = top_k or self.config.top_k
        pool = self.config.pool_size if self.config.reranker else k
        latencies: dict[str, float] = {}
        candidates: list[dict] = []

        with span("retrieve", "RETRIEVER", input__value=question) as retrieve_span:

            if self.config.method in ("dense", "hybrid_rrf"):

                if vector is None:
                    t0 = time.perf_counter()
                    vector = self.embed(question)
                    latencies["embedding"] = _get_time_ms(t0)

                t0 = time.perf_counter()

                with span("dense_search", "RETRIEVER") as current:
                    dense = [
                        {**c, "dense_score": c["score"]}
                            for c in self._dense(vector, pool, owner)
                    ]
                    set_attributes(current, **document_attributes(dense, "dense_score"))

                if self.config.method == "hybrid_rrf":

                    with span("bm25", "RETRIEVER") as current:
                        sparse = self._sparse(question, pool, owner)
                        set_attributes(current, **document_attributes(sparse, "score"))

                    with span("fusion", "CHAIN") as current:
                        candidates = reciprocal_rank_fusion(
                            rankings=[dense, sparse],
                            top_k=pool
                        )
                        set_attributes(current, **document_attributes(candidates, "rrf_score"))

                else:
                    candidates = dense

                latencies["retrieval"] = _get_time_ms(t0)

            else:
                t0 = time.perf_counter()

                with span("bm25", "RETRIEVER") as current:
                    candidates = self._sparse(question, pool, owner)
                    set_attributes(current, **document_attributes(candidates, "score"))

                latencies["retrieval"] = _get_time_ms(t0)

            if self.config.reranker:
                from shared.retrieval import rerank

                t0 = time.perf_counter()

                with span("rerank", "RERANKER", reranker__top_k=k) as current:
                    candidates = rerank(question, candidates, k)
                    set_attributes(
                        current,
                        **document_attributes(candidates[:k], "rerank_score", prefix="reranker__output"),
                    )

                latencies["rerank"] = _get_time_ms(t0)

            set_attributes(retrieve_span, **document_attributes(candidates[:k], self.score_key))

        return RetrievalResult(
            chunks=candidates[:k], 
            latencies_ms=latencies
        )

    def rewrite(self, question: str, history: Sequence[tuple[str, str]]) -> str:

        messages = build_messages(history, question, self.config.memory.prompt_version)

        with span(
            "rewrite",
            "LLM",
            input__value=question,
            llm__model_name=self.rewriter.model,
            llm__provider=self.rewriter.provider,
        ) as current:

            try:
                raw = self.rewriter.chat(messages, json_format=True).text
            except requests.RequestException:
                current.set_attribute("scribe.rewrite_failed", True)
                return question

            rewritten = parse_rewrite(raw, history, question)["pregunta"]
            set_attributes(current, output__value=rewritten)

        return rewritten

    def retrieve_fused(
        self,
        question: str,
        rewritten: str,
        top_k: int | None = None,
        vector: list[float] | None = None,
        owner: str | None = None,
    ) -> RetrievalResult:

        literal = self.retrieve(question, top_k, vector, owner)
        second = self.retrieve(rewritten, top_k, owner=owner)

        latencies = _add_latencies(literal.latencies_ms, second.latencies_ms)

        chunks = reciprocal_rank_fusion(
            rankings=[literal.chunks, second.chunks],
            k_constant=self.config.memory.rrf_k,
            top_k=top_k or self.config.top_k,
        )

        return RetrievalResult(chunks=chunks, latencies_ms=latencies)

    def retrieve_with_history(
        self,
        question: str,
        history: Sequence[tuple[str, str]],
        top_k: int | None = None,
        on_step: StepCallback = _no_step,
        vector: list[float] | None = None,
        owner: str | None = None,
    ) -> tuple[RetrievalResult, str | None]:

        if not (self.config.memory.enabled and history):
            on_step("busqueda", "en_curso", {})
            return self.retrieve(question, top_k, vector, owner), None

        on_step("reescritura", "en_curso", {})
        t0 = time.perf_counter()
        rewritten = self.rewrite(question, history)
        rewrite_ms = _get_time_ms(t0)
        on_step("reescritura", "hecho", {"ms": rewrite_ms, "pregunta": rewritten})
        on_step("busqueda", "en_curso", {})

        if rewritten == question:
            retrieved = self.retrieve(question, top_k, vector, owner)
        else:
            retrieved = self.retrieve_fused(question, rewritten, top_k, vector, owner)

        latencies = {"rewrite": rewrite_ms, **retrieved.latencies_ms}

        return RetrievalResult(chunks=retrieved.chunks, latencies_ms=latencies), rewritten

    def run(
        self,
        question: str,
        top_k: int | None = None,
        history: Sequence[tuple[str, str]] = (),
        on_step: StepCallback = _no_step,
        cancelled: Callable[[], bool] = lambda: False,
        previous_chunks: Sequence[dict] = (),
        rewrite: bool = True,
        owner: str | None = None,
    ) -> PipelineResult:

        with span("query", "CHAIN", input__value=question, scribe__history_turns=len(history)) as root:
            result = self._run(question, top_k, history, on_step, cancelled, previous_chunks, rewrite, owner)
            set_attributes(
                root,
                output__value=result.answer,
                scribe__abstained=result.abstained,
                scribe__rewritten_question=result.rewritten_question,
                scribe__route=result.route,
                scribe__route_predicted=result.route_predicted,
            )

        return result

    def route(self, question: str, on_step: StepCallback) -> tuple[RouteDecision, list[float] | None, dict[str, float]]:

        latencies: dict[str, float] = {}
        vector = None
        t0 = time.perf_counter()

        with span("router", "CHAIN", input__value=question) as current:
            decision = self.router.by_rule(question)

            if decision is None:
                t_embed = time.perf_counter()
                vector = self.embed(question)
                latencies["embedding"] = _get_time_ms(t_embed)
                decision = self.router.by_vector(vector)

            set_attributes(
                current,
                scribe__route=decision.route,
                scribe__route_predicted=decision.predicted,
                scribe__route_confidence=decision.confidence,
                scribe__route_source=decision.source,
            )

        latencies["router"] = _get_time_ms(t0)
        on_step(
            "enrutador",
            "hecho",
            {
                "ms": latencies["router"],
                "ruta": decision.route,
                "ruta_predicha": decision.predicted,
                "confianza": decision.confidence,
                "origen": decision.source,
            },
        )

        return decision, vector, latencies

    def fixed_result(
        self, question: str, decision: RouteDecision, latencies: dict[str, float], t_total: float, previous_turns: bool = False
    ) -> PipelineResult:

        answer = fixed_answer(decision.route, self.documents(), courtesy_kind(question), previous_turns)
        latencies["total"] = _get_time_ms(t_total)

        return PipelineResult(
            answer=answer,
            chunks=[],
            abstained=False,
            grounding=None,
            latencies_ms=latencies,
            route=decision.route,
            route_predicted=decision.predicted,
            route_confidence=decision.confidence,
            route_source=decision.source,
        )

    def _run(
        self,
        question: str,
        top_k: int | None,
        history: Sequence[tuple[str, str]],
        on_step: StepCallback,
        cancelled: Callable[[], bool],
        previous_chunks: Sequence[dict] = (),
        rewrite: bool = True,
        owner: str | None = None,
    ) -> PipelineResult:

        t_total = time.perf_counter()
        decision = None
        vector = None
        latencies: dict[str, float] = {}

        if self.router is not None:
            decision, vector, latencies = self.route(question, on_step)

            if decision.route in FIXED_ROUTES:
                return self.fixed_result(question, decision, latencies, t_total, bool(history))

        retrieved, rewritten = self.retrieve_with_history(question, history if rewrite else (), top_k, on_step, vector, owner)
        question_to_answer = rewritten or question
        latencies = _add_latencies(latencies, retrieved.latencies_ms)
        route_fields = {
            "route": decision.route if decision else None,
            "route_predicted": decision.predicted if decision else None,
            "route_confidence": decision.confidence if decision else None,
            "route_source": decision.source if decision else None,
        }
        chunks = add_previous_sources(retrieved.chunks, previous_chunks, self.config.memory.reuse_sources)
        search_ms = round(sum(latencies.get(stage, 0.0) for stage in ("embedding", "retrieval")), 2)
        on_step("busqueda", "hecho", {"ms": search_ms, "chunks": chunks, "score_key": self.score_key})

        if self.config.reranker:
            on_step("reranking", "hecho", {"ms": latencies.get("rerank")})
        else:
            on_step("reranking", "omitido", {})

        abstain = self.config.abstention.enabled and should_abstain(
            chunks=chunks, 
            min_score=self.config.abstention.min_score, 
            score_key=self.score_key
        )

        if self.config.abstention.enabled:
            on_step("abstencion", "hecho", {"abstiene": abstain})

        if abstain:
            latencies["total"] = _get_time_ms(t_total)

            return PipelineResult(
                answer=ABSTENTION_ANSWER,
                chunks=chunks,
                abstained=True,
                grounding=None,
                latencies_ms=latencies,
                provider=self.llm.provider,
                model=self.llm.model,
                rewritten_question=rewritten,
                **route_fields,
            )

        prompt = ANSWER_PROMPTS[self.config.prompt_version].format(
            context=build_context_text(chunks),
            question=question_to_answer,
        )

        if self.config.memory.answer_history and history:
            prompt = with_history(prompt, format_history(history))

        if cancelled():
            raise QueryCancelled()

        on_step(
            "llm",
            "en_curso",
            {"fragmentos": len(chunks), "proveedor": self.llm.provider, "modelo": self.llm.model},
        )
        t0 = time.perf_counter()

        with span(
            "llm",
            "LLM",
            input__value=prompt,
            llm__model_name=self.llm.model,
            llm__provider=self.llm.provider,
        ) as current:
            if self.config.prompt_version in STRUCTURED_PROMPTS:
                completion = self.llm.chat(
                    [{"role": "user", "content": prompt}],
                    json_format=SCHEMAS[self.config.prompt_version],
                )
            else:
                completion = self.llm.complete(prompt)

            set_attributes(
                current,
                output__value=completion.text,
                llm__token_count__prompt=completion.tokens_in,
                llm__token_count__completion=completion.tokens_out,
            )

        latencies["llm"] = _get_time_ms(t0)
        answer, status = completion.text, None

        if self.config.prompt_version in STRUCTURED_PROMPTS:
            parsed = parse_structured(completion.text)
            answer, status = render(parsed, chunks), parsed.state
        on_step(
            "llm",
            "hecho",
            {"ms": latencies["llm"], "tokens_entrada": completion.tokens_in, "tokens_salida": completion.tokens_out},
        )

        grounding = None
        
        if self.config.grounding.enabled:
            on_step("verificacion", "en_curso", {})
            t0 = time.perf_counter()

            with span("grounding", "GUARDRAIL") as current:
                grounding = self.grounder(question_to_answer, answer, [chunk_block(c) for c in chunks])
                set_attributes(
                    current,
                    scribe__grounding_score=grounding.score,
                    scribe__unsupported_sentences=len(grounding.unsupported_sentences),
                )

            latencies["grounding"] = _get_time_ms(t0)
            on_step(
                "verificacion",
                "hecho",
                {"ms": latencies["grounding"], "sin_respaldo": len(grounding.unsupported_sentences)},
            )

        abstained = status == "no_se" or answer.strip() == V1_ABSTENTION

        if abstained and status is None and self.router is not None:
            second = self.router.second_chance(vector)

            if second is not None:
                answer, chunks = fixed_answer(second.route, self.documents(), courtesy_kind(question), bool(history)), []
                route_fields |= {"route": second.route, "route_confidence": second.confidence, "route_source": second.source}

        latencies["total"] = _get_time_ms(t_total)

        return PipelineResult(
            answer=answer,
            chunks=chunks,
            abstained=abstained,
            grounding=grounding,
            latencies_ms=latencies,
            tokens_in=completion.tokens_in,
            tokens_out=completion.tokens_out,
            provider=self.llm.provider,
            model=self.llm.model,
            rewritten_question=rewritten,
            answer_status=status,
            **route_fields,
        )
