import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared.eval.data import load_questions  # noqa: E402
from shared.router import RouteClassifier  # noqa: E402
from shared.settings import settings  # noqa: E402
from shared.tracking import log_metrics, tracked_run  # noqa: E402

EXP = "segunda_oportunidad_v1"
STAGE = "router-fallback"
RESULTS_DIR = REPO_ROOT / "experiments/router-fallback/results" / EXP
ANSWERS = REPO_ROOT / "experiments/answer-policy/results/politica_respuestas_v1/answers_juzgadas.csv"
UNANSWERABLE_FILE = REPO_ROOT / "shared/eval/questions/preguntas_sin_respuesta.jsonl"
UNANSWERABLE_EXTRA = REPO_ROOT / "shared/eval/unanswerable"
PROMPT = "v2"
LR_C = 100.0
ACTIVE_ROUTES = ("meta_capacidad", "fuera_de_alcance")
EXPECTED_ROUTE = {"meta_prueba": "meta_capacidad", "fuera_prueba": "fuera_de_alcance"}
OTHER_UNANSWERABLE_135 = ("q005", "q032")
MAX_REDIRECTED_UNANSWERABLE = 2
MIN_REDIRECTED_RATE = 0.90


def load_module(name: str, path: Path):

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


system_questions = load_module("system_questions", REPO_ROOT / "experiments/system-questions/run.py")


def train_classifier() -> RouteClassifier:

    train, _ = system_questions.router_frames(system_questions.load_sets())
    X = system_questions.encode(system_questions.get_embedder(), train["pregunta"].tolist())
    model = system_questions.make_lr(LR_C).fit(X, train["ruta"].to_numpy())
    classifier = RouteClassifier(
        classes=[str(c) for c in model.classes_],
        coef=model.coef_,
        intercept=model.intercept_,
        min_confidence=0.0,
        embedding_model=settings.embedding_model,
    )

    if not np.allclose(np.vstack([classifier.probabilities(v) for v in X]), model.predict_proba(X), atol=1e-4):
        raise SystemExit("las probabilidades exportadas no coinciden con scikit-learn")

    return classifier


def with_routes(answers: pd.DataFrame, classifier: RouteClassifier) -> pd.DataFrame:

    questions = answers.drop_duplicates("id")[["id", "pregunta"]]
    vectors = system_questions.encode(system_questions.get_embedder(), questions["pregunta"].tolist())
    predictions = [classifier.predict(v) for v in vectors]
    routes = questions.assign(ruta_ganadora=[p[0] for p in predictions], confianza=[round(p[1], 4) for p in predictions])
    answers = answers.merge(routes[["id", "ruta_ganadora", "confianza"]], on="id")
    redirected = (answers["estado"] == "no_se") & answers["ruta_ganadora"].isin(ACTIVE_ROUTES)

    return answers.assign(redirigida=redirected)


def detail(frame: pd.DataFrame) -> list[dict]:

    return frame[["id", "grupo", "pregunta", "estado", "ruta_ganadora", "confianza", "respuesta"]].to_dict("records")


def evaluate(run: pd.DataFrame, unanswerable_42: set[str]) -> dict:

    real = run[run["grupo"] == "reales_135"]
    pool_42 = run[run["id"].isin(unanswerable_42)]
    targets = run[run["grupo"].isin(EXPECTED_ROUTE)]
    abstained = targets[targets["estado"] == "no_se"]
    good = abstained["ruta_ganadora"] == abstained["grupo"].map(EXPECTED_ROUTE)
    rate = float(good.mean()) if len(abstained) else 0.0
    other_unanswerable = real[real["id"].isin(OTHER_UNANSWERABLE_135)]

    checks = {
        "sin_respuesta_redirigidas_max_2": int(pool_42["redirigida"].sum()) <= MAX_REDIRECTED_UNANSWERABLE,
        "meta_y_fuera_redirigidas_bien_min_90": rate >= MIN_REDIRECTED_RATE,
        "reales_135_identicas": int(real["redirigida"].sum()) == 0,
    }

    return {
        "sin_respuesta_42": {
            "no_se": f"{int((pool_42['estado'] == 'no_se').sum())}/{len(pool_42)}",
            "redirigidas": f"{int(pool_42['redirigida'].sum())}/{len(pool_42)}",
            "detalle_redirigidas": detail(pool_42[pool_42["redirigida"]]),
        },
        "meta_y_fuera": {
            "terminaron_no_se": f"{len(abstained)}/{len(targets)}",
            "por_grupo_no_se": {g: f"{int((f['estado'] == 'no_se').sum())}/{len(f)}" for g, f in targets.groupby("grupo")},
            "redirigidas_bien": f"{int(good.sum())}/{len(abstained)}",
            "fallos": detail(abstained[~good]),
            "sin_no_se": detail(targets[targets["estado"] != "no_se"]),
        },
        "reales_135": {
            "no_se": f"{int((real['estado'] == 'no_se').sum())}/{len(real)}",
            "redirigidas": f"{int(real['redirigida'].sum())}/{len(real)}",
            "detalle_redirigidas": detail(real[real["redirigida"]]),
        },
        "otras_sin_respuesta_de_las_135": detail(other_unanswerable),
        "criterios": checks,
        "cumple": all(checks.values()),
    }


def main() -> dict:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "summary.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    answers = pd.read_csv(ANSWERS, sep=";", keep_default_na=False)
    answers = answers[answers["prompt"] == PROMPT]
    unanswerable_42 = _file_ids() | {q["id"] for q in load_questions(str(UNANSWERABLE_EXTRA))}

    classifier = train_classifier()
    classifier.save(RESULTS_DIR / "router_reentrenado.npz")
    routed = with_routes(answers, classifier)
    routed.to_csv(RESULTS_DIR / "answers_con_ruta.csv", sep=";", index=False)

    by_run = {str(run): evaluate(frame, unanswerable_42) for run, frame in routed.groupby("corrida")}
    summary = {
        "exp": EXP,
        "prompt": PROMPT,
        "rutas_activas": list(ACTIVE_ROUTES),
        "n_sin_respuesta": len(unanswerable_42),
        "por_corrida": by_run,
        "se_adopta": all(r["cumple"] for r in by_run.values()),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    params = {"modelo_generacion": "llama3.2:3b", "embedder": settings.embedding_model, "prompt": PROMPT, "rutas_activas": ",".join(ACTIVE_ROUTES)}

    with tracked_run(STAGE, EXP, params):
        for run, part in by_run.items():
            log_metrics({f"{k}_corrida{run}": float(v) for k, v in part["criterios"].items()})

    return summary


def _file_ids() -> set[str]:

    return {json.loads(line)["id"] for line in UNANSWERABLE_FILE.read_text(encoding="utf-8").splitlines() if line.strip()}


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1, default=str))
