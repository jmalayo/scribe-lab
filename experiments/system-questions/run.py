import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.evaluation.prompts import prompt_v3  # noqa: E402
from experiments.router.run import (  # noqa: E402
    choose_threshold,
    confusion,
    cv_probabilities,
    encode,
    make_lr,
    per_route,
    route_with_threshold,
)
from shared.eval.data import load_questions  # noqa: E402
from shared.eval.grounding import abstained  # noqa: E402
from shared.ingest import get_embedder  # noqa: E402
from shared.llm import build_llm  # noqa: E402
from shared.pipeline import (  # noqa: E402
    MemoryConfig,
    Pipeline,
    PipelineConfig,
    RouterConfig,
)
from shared.prompts import ANSWER_PROMPT_V1, ANSWER_PROMPTS  # noqa: E402
from shared.router import CORPUS, fixed_answer, normalize  # noqa: E402
from shared.settings import settings  # noqa: E402
from shared.tracking import log_metrics, tracked_run  # noqa: E402

EXP = "preguntas_sistema_v1"
STAGE = "system-questions"
PHASE = "prueba"
RESULTS_DIR = REPO_ROOT / "experiments/system-questions/results" / EXP
ROUTER_SET = REPO_ROOT / "shared/eval/router/preguntas_enrutador.csv"
REALISTIC_SET = REPO_ROOT / "shared/eval/router/preguntas_corpus_realistas.csv"
SPLIT_135 = REPO_ROOT / "shared/eval/router/division_135_por_grupo.csv"
COLLECTION = "exp_paired_293_73"
ANSWER_MODEL = "llama3.2:3b"
SEED = 42
RUNS_PER_PROMPT = 2
QDRANT_TIMEOUT_S = 120
RETRIES = 3
MIXED_META = [{"id": "MM-01", "pregunta": "Hola, ¿en qué puedes ayudarme?"}]
DESCRIPTION_MARKER = "respondo preguntas sobre estos documentos"
META_MIN_RATE = 0.90
CANDIDATE_PROMPT = "v1_meta"
REDACCION = 2
ASSISTANT_TOKEN = "ASISTENTE"
CANDIDATE_TEMPLATE = ANSWER_PROMPT_V1.replace(
    "Responde en español,",
    "Antes de responder, revisa la pregunta: si pregunta por ti como asistente y no por el contenido de los "
    "documentos (qué puedes hacer, para qué sirves, qué documentos o fuentes tienes, cómo usarte, quién eres, "
    f"qué idiomas entiendes), aunque empiece con un saludo, responde solo con la palabra {ASSISTANT_TOKEN} y nada más.\n\n"
    "Responde en español,",
)

CORRECTNESS_PROMPT, CORRECTNESS_SCHEMA = prompt_v3()
JUDGE_OPTIONS = {"temperature": 0.0, "num_ctx": 4096, "num_predict": 1000, "seed": SEED}


def build_pipeline(prompt_version: str) -> Pipeline:

    ANSWER_PROMPTS.setdefault(CANDIDATE_PROMPT, CANDIDATE_TEMPLATE)

    config = PipelineConfig.from_yaml(REPO_ROOT / "app/config/pipeline.yaml").model_copy(
        update={
            "collection": COLLECTION,
            "prompt_version": prompt_version,
            "memory": MemoryConfig(),
            "router": RouterConfig(),
        }
    )
    llm = build_llm("ollama", ANSWER_MODEL, max_tokens=config.llm.max_tokens)
    llm.options["seed"] = SEED

    from qdrant_client import QdrantClient

    client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=QDRANT_TIMEOUT_S)

    return Pipeline(config, client, get_embedder(), llm)


def run_with_retries(pipeline: Pipeline, question: str):

    for attempt in range(1, RETRIES + 1):
        try:
            return pipeline.run(question)
        except Exception as exc:
            if attempt == RETRIES:
                raise
            print(f"reintento {attempt} por {type(exc).__name__}: {question[:60]}", flush=True)
            time.sleep(10 * attempt)


def register_candidate(documents: list[str]) -> str:

    ANSWER_PROMPTS[CANDIDATE_PROMPT] = CANDIDATE_TEMPLATE

    return fixed_answer("meta_capacidad", documents)


def substitute(answer: str, prompt: str, description: str) -> str:

    if prompt == CANDIDATE_PROMPT and re.search(rf"\b{ASSISTANT_TOKEN}\b", answer):
        return description

    return answer


def has_description(answer: str) -> bool:

    return DESCRIPTION_MARKER in normalize(answer)


def load_sets() -> dict[str, pd.DataFrame]:

    router = pd.read_csv(ROUTER_SET, dtype=str)
    realistic = pd.read_csv(REALISTIC_SET, dtype=str)
    split = pd.read_csv(SPLIT_135, dtype=str).set_index("id")["split"]
    real = pd.DataFrame(load_questions())
    real = real.assign(split=real["id"].map(split), pregunta=real["question"])

    meta = router[router["ruta"] == "meta_capacidad"]

    return {
        "router": router,
        "realistic": realistic,
        "real": real,
        "meta_train": meta[meta["split"] == "train"][["id", "pregunta"]],
        "meta_test": pd.concat([meta[meta["split"] == "test"][["id", "pregunta"]], pd.DataFrame(MIXED_META)]),
        "corpus_train_realistic": realistic[realistic["split_sugerido"] == "train"][["id", "pregunta"]],
        "corpus_test": pd.concat(
            [
                realistic[realistic["split_sugerido"] == "test"][["id", "pregunta"]].assign(origen="realista"),
                router[(router["ruta"] == CORPUS) & (router["split"] == "test")][["id", "pregunta"]].assign(origen="enrutador"),
                real[real["split"] == "test"][["id", "pregunta"]].assign(origen="reales_135"),
            ]
        ),
    }


def answer_all(pipeline: Pipeline, questions: pd.DataFrame, prompt: str, run: int, group: str) -> list[dict]:

    rows = []
    description = fixed_answer("meta_capacidad", pipeline.documents())

    for q in questions.itertuples():
        result = run_with_retries(pipeline, q.pregunta)
        answer = substitute(result.answer, prompt, description)
        rows.append({
            "grupo": group,
            "origen": getattr(q, "origen", group),
            "id": q.id,
            "pregunta": q.pregunta,
            "prompt": prompt,
            "corrida": run,
            "respuesta": answer,
            "respuesta_modelo": result.answer,
            "abstencion": abstained(answer),
            "descripcion": has_description(answer),
            "tokens_entrada": result.tokens_in,
            "tokens_salida": result.tokens_out,
            "latencia_llm_ms": result.latencies_ms.get("llm"),
        })

    return rows


def judge_one(question: str, expected: str, answer: str) -> str | None:

    resp = requests.post(
        f"{settings.llm_host}/api/generate",
        timeout=600,
        json={
            "model": settings.llm_model_judge,
            "prompt": CORRECTNESS_PROMPT.format(question=question, expected=expected, answer=answer or "(vacía)"),
            "stream": False,
            "think": False,
            "format": CORRECTNESS_SCHEMA,
            "options": JUDGE_OPTIONS,
        },
    )
    resp.raise_for_status()

    try:
        verdict = json.loads(resp.json().get("response", "")).get("veredicto")
    except json.JSONDecodeError:
        return None

    return verdict if verdict in CORRECTNESS_SCHEMA["properties"]["veredicto"]["enum"] else None


def add_correctness(answers: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:

    expected = real.set_index("id")["expected_answer"].to_dict()
    unanswerable = set(real[real["gold_spans"].map(len) == 0]["id"])
    cache: dict[tuple[str, str], str | None] = {}
    verdicts, correct = [], []

    for r in answers.itertuples():

        if r.origen != "reales_135":
            verdicts.append(None)
            correct.append(not r.abstencion and not r.descripcion)
            continue

        key = (r.id, r.respuesta)

        if key not in cache:
            cache[key] = judge_one(r.pregunta, expected[r.id], r.respuesta)

        verdict = cache[key]
        verdicts.append(verdict)
        correct.append(verdict == "abstencion" if r.id in unanswerable else verdict == "correcta")

    return answers.assign(veredicto=verdicts, correcta=correct)


def consistent(answers: pd.DataFrame, prompt: str, column: str) -> pd.Series:

    table = answers[answers["prompt"] == prompt].pivot_table(index="id", columns="corrida", values=column, aggfunc="first")

    return table.apply(lambda row: row.iloc[0] if row.nunique() == 1 else None, axis=1)


def option_c(answers: pd.DataFrame) -> dict:

    corpus = answers[answers["grupo"] == "corpus_test"]
    meta = answers[answers["grupo"] == "meta_test"]

    base = consistent(corpus, "v1", "correcta")
    new = consistent(corpus, CANDIDATE_PROMPT, "correcta")
    noisy_base = sorted(base[base.isna()].index)
    noisy_new = sorted(new[new.isna()].index)
    regressions = sorted(i for i in base.index if base[i] == True and new.get(i) == False)  # noqa: E712
    gains = sorted(i for i in base.index if base[i] == False and new.get(i) == True)  # noqa: E712

    meta_new = meta[meta["prompt"] == CANDIDATE_PROMPT]
    meta_hits = meta_new.groupby("id")["descripcion"].all()
    displaced = corpus[(corpus["prompt"] == CANDIDATE_PROMPT) & corpus["descripcion"]]

    def rows(ids, frame):
        return frame[frame["id"].isin(ids)][["id", "origen", "prompt", "corrida", "pregunta", "veredicto", "respuesta"]].to_dict("records")

    meta_rate = float(meta_hits.mean())
    checks = {
        "regresiones_corpus_cero": len(regressions) == 0,
        "meta_con_descripcion_minimo": meta_rate >= META_MIN_RATE,
        "corpus_sin_descripcion": displaced.empty,
    }

    return {
        "n_corpus_prueba": int(base.size),
        "n_corpus_por_origen": corpus[corpus["prompt"] == "v1"].drop_duplicates("id")["origen"].value_counts().to_dict(),
        "ruido_prompt_actual": {"n": len(noisy_base), "ids": noisy_base},
        "ruido_prompt_nuevo": {"n": len(noisy_new), "ids": noisy_new},
        "correctas_prompt_actual": f"{int((base == True).sum())}/{base.size}",  # noqa: E712
        "correctas_prompt_nuevo": f"{int((new == True).sum())}/{new.size}",  # noqa: E712
        "regresiones": {"n": len(regressions), "detalle": rows(regressions, corpus)},
        "ganancias": {"n": len(gains), "ids": gains},
        "meta_con_descripcion": f"{int(meta_hits.sum())}/{meta_hits.size}",
        "meta_fallos": rows(sorted(meta_hits[~meta_hits].index), meta_new),
        "corpus_con_descripcion": {"n": int(displaced["id"].nunique()), "detalle": displaced[["id", "corrida", "pregunta", "respuesta"]].to_dict("records")},
        "costo": {
            "tokens_entrada_p50_actual": float(corpus[corpus["prompt"] == "v1"]["tokens_entrada"].median()),
            "tokens_entrada_p50_nuevo": float(corpus[corpus["prompt"] == CANDIDATE_PROMPT]["tokens_entrada"].median()),
            "latencia_llm_p50_actual_ms": float(corpus[corpus["prompt"] == "v1"]["latencia_llm_ms"].median()),
            "latencia_llm_p50_nuevo_ms": float(corpus[corpus["prompt"] == CANDIDATE_PROMPT]["latencia_llm_ms"].median()),
        },
        "criterios": checks,
        "se_adopta": all(checks.values()),
    }


def router_frames(sets: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:

    router, realistic, real = sets["router"], sets["realistic"], sets["real"]
    others = router[router["ruta"] != CORPUS]

    def frame(split: str) -> pd.DataFrame:
        parts = [
            others[others["split"] == split][["id", "pregunta", "ruta", "dificil"]],
            realistic[realistic["split_sugerido"] == split][["id", "pregunta", "ruta", "dificil"]],
            real[real["split"] == split][["id", "pregunta"]].assign(ruta=CORPUS, dificil="0"),
        ]
        if split == "test":
            parts.append(router[(router["ruta"] == CORPUS) & (router["split"] == "test")][["id", "pregunta", "ruta", "dificil"]])
        return pd.concat(parts, ignore_index=True)

    return frame("train"), frame("test")


def option_a(sets: dict[str, pd.DataFrame]) -> dict:

    train, test = router_frames(sets)
    embedder = get_embedder()
    X_train = encode(embedder, train["pregunta"].tolist())
    X_test = encode(embedder, test["pregunta"].tolist())
    y_train, y_test = train["ruta"].to_numpy(), test["ruta"].to_numpy()

    model = make_lr(100.0)
    oof = cv_probabilities(model, X_train, y_train)
    classes = np.array(sorted(set(y_train)))
    threshold = choose_threshold(classes, oof, y_train)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)
    routed = route_with_threshold(classes, probs, threshold["umbral"])

    is_corpus = y_test == CORPUS
    other_easy = ~is_corpus & (test["dificil"] != "1").to_numpy()
    deviated = test[is_corpus & (routed != CORPUS)].assign(ruta_predicha=routed[is_corpus & (routed != CORPUS)])
    deviated = deviated.assign(confianza=probs[is_corpus & (routed != CORPUS)].max(axis=1).round(4))
    accuracy = float((routed[other_easy] == y_test[other_easy]).mean())
    n_corpus = int(is_corpus.sum())
    checks = {"cero_desvios_corpus": deviated.empty, "acierto_otras_rutas_minimo": accuracy >= META_MIN_RATE}

    return {
        "n_entrenamiento": len(train),
        "n_entrenamiento_corpus": int((y_train == CORPUS).sum()),
        "n_prueba_corpus": n_corpus,
        "cota_regla_de_tres": round(3 / n_corpus, 4),
        "umbral": threshold,
        "desvios_corpus": {"n": len(deviated), "detalle": deviated[["id", "pregunta", "ruta_predicha", "confianza"]].to_dict("records")},
        "acierto_otras_rutas": f"{int((routed[other_easy] == y_test[other_easy]).sum())}/{int(other_easy.sum())}",
        "acierto_otras_rutas_tasa": round(accuracy, 4),
        "acierto_otras_rutas_sin_umbral": f"{int((classes[probs.argmax(1)][other_easy] == y_test[other_easy]).sum())}/{int(other_easy.sum())}",
        "desvios_corpus_sin_umbral": int((classes[probs.argmax(1)][is_corpus] != CORPUS).sum()),
        "por_ruta": per_route(routed, y_test, np.ones(len(y_test), dtype=bool)),
        "confusion": confusion(routed, y_test, np.ones(len(y_test), dtype=bool)),
        "criterios": checks,
        "se_adopta": all(checks.values()),
    }


def phase_adjust(sets: dict[str, pd.DataFrame]) -> dict:

    pipeline = build_pipeline(CANDIDATE_PROMPT)
    register_candidate(pipeline.documents())
    pipeline.run("calentamiento")
    rows = answer_all(pipeline, sets["meta_train"], CANDIDATE_PROMPT, 1, "meta_train")
    rows += answer_all(pipeline, sets["corpus_train_realistic"], CANDIDATE_PROMPT, 1, "corpus_train")
    answers = pd.DataFrame(rows)
    answers.to_csv(RESULTS_DIR / f"answers_ajuste_redaccion{REDACCION}.csv", sep=";", index=False)
    meta = answers[answers["grupo"] == "meta_train"]
    corpus = answers[answers["grupo"] == "corpus_train"]

    return {
        "meta_con_descripcion": f"{int(meta['descripcion'].sum())}/{len(meta)}",
        "meta_fallos": meta[~meta["descripcion"]][["id", "pregunta", "respuesta"]].to_dict("records"),
        "corpus_con_descripcion": corpus[corpus["descripcion"]][["id", "pregunta", "respuesta"]].to_dict("records"),
        "corpus_abstenciones": f"{int(corpus['abstencion'].sum())}/{len(corpus)}",
    }


def phase_test(sets: dict[str, pd.DataFrame]) -> dict:

    answers_path = RESULTS_DIR / "answers_prueba.csv"

    if answers_path.exists():
        answers = pd.read_csv(answers_path, sep=";", keep_default_na=False)
        answers[["abstencion", "descripcion"]] = answers[["abstencion", "descripcion"]].astype(str).eq("True")
    else:
        blocks = []
        t0 = time.perf_counter()

        for prompt in ("v1", CANDIDATE_PROMPT):

            pipeline = build_pipeline(prompt)
            register_candidate(pipeline.documents())
            run_with_retries(pipeline, "calentamiento")

            for run in range(1, RUNS_PER_PROMPT + 1):
                block_path = RESULTS_DIR / f"answers_prueba_{prompt}_{run}.csv"

                if not block_path.exists():
                    rows = answer_all(pipeline, sets["meta_test"], prompt, run, "meta_test")
                    rows += answer_all(pipeline, sets["corpus_test"], prompt, run, "corpus_test")
                    pd.DataFrame(rows).to_csv(block_path, sep=";", index=False)
                    print(f"{block_path.name} listo a los {time.perf_counter() - t0:.0f} s", flush=True)

                blocks.append(pd.read_csv(block_path, sep=";", keep_default_na=False))

        answers = pd.concat(blocks, ignore_index=True)
        answers[["abstencion", "descripcion"]] = answers[["abstencion", "descripcion"]].astype(str).eq("True")
        answers.to_csv(answers_path, sep=";", index=False)

    answers = add_correctness(answers, sets["real"])
    answers.to_csv(RESULTS_DIR / "answers_prueba_juzgadas.csv", sep=";", index=False)

    return {
        "opcion_c": option_c(answers),
        "opcion_b": {
            "estado": "no corrida por dependencia",
            "motivo": "la abstención del LLM es texto libre («No lo sé…»), detectado por subcadena en abstained(); "
            "no hay una salida estructurada que el código pueda leer",
        },
        "opcion_a": option_a(sets),
    }


def main() -> dict:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / (f"summary_ajuste_redaccion{REDACCION}.json" if PHASE == "ajuste" else "summary_prueba.json")

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    sets = load_sets()
    summary = {
        "exp": EXP,
        "fase": PHASE,
        "redaccion": REDACCION,
        "prompt_candidato": CANDIDATE_TEMPLATE,
        "modelo": ANSWER_MODEL,
        "juez": settings.llm_model_judge,
        "semilla": SEED,
    }
    summary |= phase_adjust(sets) if PHASE == "ajuste" else phase_test(sets)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    if PHASE == "prueba":
        for name, key in (("opcion_c", "opcion_c"), ("opcion_a", "opcion_a")):
            params = {"opcion": name, "modelo_generacion": ANSWER_MODEL, "juez": settings.llm_model_judge, "embedder": settings.embedding_model}
            with tracked_run(STAGE, f"{EXP}-{name}", params):
                part = summary[key]
                log_metrics({k: v for k, v in part.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
                log_metrics({k: float(v) for k, v in part["criterios"].items()})

    return summary


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1, default=str))
