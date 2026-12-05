import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared.router import RouteClassifier  # noqa: E402
from shared.settings import settings  # noqa: E402
from shared.tracking import log_metrics, tracked_run  # noqa: E402

EXP = "estado_binario_v1"
STAGE = "answer-status"
RESULTS_DIR = REPO_ROOT / "experiments/answer-status/results" / EXP
BASE_ANSWERS = REPO_ROOT / "experiments/answer-policy/results/politica_respuestas_v1/answers_juzgadas.csv"
FALLBACK_ROUTER = REPO_ROOT / "experiments/router-fallback/results/segunda_oportunidad_v1/router_reentrenado.npz"
BASE_PROMPT = "v1"
VARIANTS = ("v2a", "v2b")
GROUPS = ("reales_135", "sin_respuesta_extra", "conceptuales", "meta_prueba")
RUNS_PER_PROMPT = 2
CORRECT_TOLERANCE = 1
MAX_EXTRA_HALLUCINATIONS = 1
FALLBACK_ROUTES = ("meta_capacidad", "fuera_de_alcance")


def load_module(name: str, path: Path):

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


policy = load_module("answer_policy", REPO_ROOT / "experiments/answer-policy/run.py")
system_questions = policy.system_questions


def generate(sets: dict[str, list[dict]]) -> pd.DataFrame:

    blocks = []
    t0 = time.perf_counter()

    for prompt in VARIANTS:

        pipeline = system_questions.build_pipeline(prompt)
        system_questions.run_with_retries(pipeline, "calentamiento")

        for run in range(1, RUNS_PER_PROMPT + 1):
            path = RESULTS_DIR / f"answers_{prompt}_{run}.csv"

            if not path.exists():
                rows = []
                for group in GROUPS:
                    rows += policy.answer_block(pipeline, sets[group], group, prompt, run)
                pd.DataFrame(rows).to_csv(path, sep=";", index=False)
                print(f"{path.name} listo a los {time.perf_counter() - t0:.0f} s", flush=True)

            blocks.append(pd.read_csv(path, sep=";", keep_default_na=False))

    answers = pd.concat(blocks, ignore_index=True)
    answers["gold_recuperado"] = answers["gold_recuperado"].astype(str).eq("True")

    return answers


def base_answers() -> pd.DataFrame:

    base = pd.read_csv(BASE_ANSWERS, sep=";", keep_default_na=False)
    base = base[base["prompt"] == BASE_PROMPT]
    base["gold_recuperado"] = base["gold_recuperado"].astype(str).eq("True")

    return base


def decide(base: dict, new: dict) -> dict:

    checks = {
        "correctas_115_min_base_menos_1": new["correctas_115"] >= base["correctas_115"] - CORRECT_TOLERANCE,
        "alucinaciones_max_base_mas_1": new["alucinaciones"] <= base["alucinaciones"] + MAX_EXTRA_HALLUCINATIONS,
        "falsas_negaciones_max_base": new["falsas_negaciones_115"] <= base["falsas_negaciones_115"],
    }

    return {"criterios": checks, "cumple": all(checks.values())}


def fallback_rule_3(frame: pd.DataFrame, classifier: RouteClassifier) -> dict:

    real = frame[(frame["grupo"] == "reales_135") & (frame["estado"] == "no_se")]

    if real.empty:
        return {"no_se": 0, "redirigidas": 0, "detalle": []}

    vectors = system_questions.encode(system_questions.get_embedder(), real["pregunta"].tolist())
    routes = [classifier.predict(v) for v in vectors]
    real = real.assign(ruta_ganadora=[r[0] for r in routes], confianza=[round(r[1], 4) for r in routes])
    redirected = real[real["ruta_ganadora"].isin(FALLBACK_ROUTES)]

    return {
        "no_se": len(real),
        "redirigidas": len(redirected),
        "detalle": redirected[["id", "pregunta", "ruta_ganadora", "confianza"]].to_dict("records"),
    }


def main() -> dict:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "summary.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    sets = policy.load_sets()
    answers = policy.judge(generate(sets), sets)
    answers.to_csv(RESULTS_DIR / "answers_juzgadas.csv", sep=";", index=False)
    base = base_answers()

    answerable_ids = {q["id"] for q in sets["reales_135"] if policy.answerable(q)}
    conceptual = pd.DataFrame(sets["conceptuales"])
    classifier = RouteClassifier.load(FALLBACK_ROUTER)
    variants = {}

    for prompt in VARIANTS:

        rows = answers[answers["prompt"] == prompt]
        by_run = {}

        for run in range(1, RUNS_PER_PROMPT + 1):
            frame = rows[rows["corrida"] == run]
            base_metrics = policy.metrics(base[base["corrida"] == run], answerable_ids)
            new_metrics = policy.metrics(frame, answerable_ids)
            meta = frame[frame["grupo"] == "meta_prueba"]
            by_run[str(run)] = {
                "base": {k: v for k, v in base_metrics.items() if k != "ids"},
                "variante": new_metrics,
                "conceptuales": policy.conceptual_metrics(frame, conceptual),
                "meta_no_se": f"{int((meta['estado'] == 'no_se').sum())}/{len(meta)}",
                "meta_detalle": meta[["id", "pregunta", "estado", "respuesta"]].to_dict("records"),
                "estados": frame[frame["grupo"] != "meta_prueba"]["estado"].value_counts().to_dict(),
                "decision": decide(base_metrics, new_metrics),
                "segunda_oportunidad_regla_3": fallback_rule_3(frame, classifier),
            }

        variants[prompt] = {
            "por_corrida": by_run,
            "cumple": all(r["decision"]["cumple"] for r in by_run.values()),
            "falsas_negaciones_total": sum(r["variante"]["falsas_negaciones_115"] for r in by_run.values()),
            "ruido": policy.noise(answers, prompt),
            "costo": {
                "tokens_entrada_p50": float(rows["tokens_entrada"].median()),
                "tokens_salida_p50": float(rows["tokens_salida"].median()),
                "latencia_llm_p50_ms": float(rows["latencia_llm_ms"].median()),
            },
        }

    passing = [p for p in VARIANTS if variants[p]["cumple"]]
    adopted = min(passing, key=lambda p: variants[p]["falsas_negaciones_total"]) if passing else None
    summary = {
        "exp": EXP,
        "modelo": system_questions.ANSWER_MODEL,
        "juez": settings.llm_model_judge,
        "semilla": system_questions.SEED,
        "base": f"prompt {BASE_PROMPT}, corridas de {BASE_ANSWERS.parent.name}",
        "costo_base": {
            "tokens_entrada_p50": float(base["tokens_entrada"].median()),
            "tokens_salida_p50": float(base["tokens_salida"].median()),
            "latencia_llm_p50_ms": float(base["latencia_llm_ms"].median()),
        },
        "variantes": variants,
        "se_adopta": adopted,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    params = {"modelo_generacion": system_questions.ANSWER_MODEL, "juez": settings.llm_model_judge, "prompt_base": BASE_PROMPT}

    for prompt in VARIANTS:
        with tracked_run(STAGE, f"{EXP}-{prompt}", params | {"prompt": prompt}):
            for run, part in variants[prompt]["por_corrida"].items():
                log_metrics({f"{k}_corrida{run}": v for k, v in part["variante"].items() if isinstance(v, int)})
                log_metrics({f"{k}_corrida{run}": float(v) for k, v in part["decision"]["criterios"].items()})

    return summary


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1, default=str))
