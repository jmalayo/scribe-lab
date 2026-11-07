import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared.router import FALLBACK_THRESHOLDS, RouteClassifier, Router  # noqa: E402
from shared.settings import settings  # noqa: E402

EXP = "fallback_conversacional_v1"
RESULTS_DIR = REPO_ROOT / "experiments/router-fallback-conversation/results" / EXP
FEEDBACK_SET = REPO_ROOT / "shared/eval/router/preguntas_retroalimentacion.csv"
NEW_ROUTE = "conversacion_retroalimentacion"
FALLBACK_ROUTES = ("saludo_cortesia", NEW_ROUTE, "meta_capacidad", "fuera_de_alcance")
LR_C = 100.0
MAX_UNANSWERABLE = 2
MIN_INTERNAL = 8


def load_module(name: str, path: Path):

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


v1 = load_module("router_fallback_v1", REPO_ROOT / "experiments/router-fallback-v1/run.py")
system_questions = v1.fallback.system_questions


def train() -> tuple[RouteClassifier, pd.DataFrame]:

    base, _ = system_questions.router_frames(system_questions.load_sets())
    feedback = pd.read_csv(FEEDBACK_SET, dtype=str)
    frame = pd.concat([base[["pregunta", "ruta"]], feedback[feedback["split"] == "train"][["pregunta", "ruta"]]], ignore_index=True)
    embedder = system_questions.get_embedder()
    X = system_questions.encode(embedder, frame["pregunta"].tolist())
    model = system_questions.make_lr(LR_C).fit(X, frame["ruta"].to_numpy())
    classifier = RouteClassifier(
        classes=[str(c) for c in model.classes_],
        coef=model.coef_,
        intercept=model.intercept_,
        min_confidence=0.0,
        embedding_model=settings.embedding_model,
    )

    if not np.allclose(np.vstack([classifier.probabilities(v) for v in X]), model.predict_proba(X), atol=1e-4):
        raise SystemExit("las probabilidades exportadas no coinciden con scikit-learn")

    return classifier, feedback[feedback["split"] == "test"]


def decisions(questions: list[str], classifier: RouteClassifier) -> list[dict]:

    router = Router(None, (), classifier, FALLBACK_ROUTES)
    vectors = system_questions.encode(system_questions.get_embedder(), questions)
    out = []

    for question, vector in zip(questions, vectors, strict=True):
        predicted, confidence = classifier.predict(vector)
        second = router.second_chance(vector)
        out.append({"pregunta": question, "predicha": predicted, "confianza": round(confidence, 4), "fallback": second.route if second else None})

    return out


def main() -> dict:

    summary_path = RESULTS_DIR / "summary.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    classifier, internal = train()
    answers = v1.v1_answers()
    unanswerable = v1.unanswerable_42()
    per_question = {d["pregunta"]: d for d in decisions(sorted(set(answers["pregunta"])), classifier)}
    answers = answers.assign(
        fallback=[per_question[q]["fallback"] if e == "no_se" else None for q, e in zip(answers["pregunta"], answers["estado"], strict=True)],
        predicha=[per_question[q]["predicha"] for q in answers["pregunta"]],
        confianza=[per_question[q]["confianza"] for q in answers["pregunta"]],
    )
    content = system_questions.load_sets()
    _, test_frame = system_questions.router_frames(content)
    corpus_130 = test_frame[test_frame["ruta"] == "corpus"]["pregunta"].tolist()
    content_decisions = decisions(corpus_130, classifier)
    internal_decisions = decisions(internal["pregunta"].tolist(), classifier)
    by_run = {}

    for run, frame in answers.groupby("corrida"):
        real = frame[frame["grupo"] == "reales_135"]
        pool = frame[frame["id"].isin(unanswerable)]
        meta = frame[(frame["grupo"] == "meta_prueba") & (frame["estado"] == "no_se")]
        by_run[str(run)] = {
            "reales_135_cambian": f"{int(real['fallback'].notna().sum())}/{len(real)}",
            "reales_135_detalle": real[real["fallback"].notna()][["id", "pregunta", "fallback", "confianza"]].to_dict("records"),
            "sin_respuesta_42_con_fallback": f"{int(pool['fallback'].notna().sum())}/{len(pool)}",
            "sin_respuesta_42_detalle": pool[pool["fallback"].notna()][["id", "pregunta", "fallback", "confianza"]].to_dict("records"),
            "meta_no_se_a_meta": f"{int((meta['fallback'] == 'meta_capacidad').sum())}/{len(meta)}",
        }

    taken = [d for d in content_decisions if d["predicha"] == NEW_ROUTE and d["confianza"] >= FALLBACK_THRESHOLDS[NEW_ROUTE]]
    internal_ok = [d for d in internal_decisions if d["predicha"] in (NEW_ROUTE, "saludo_cortesia")]
    checks = {
        "reales_135_sin_cambios": all(r["reales_135_cambian"].startswith("0/") for r in by_run.values()),
        "sin_respuesta_max_2": all(int(r["sin_respuesta_42_con_fallback"].split("/")[0]) <= MAX_UNANSWERABLE for r in by_run.values()),
        "contenido_130_no_tomadas": not taken,
        "prueba_interna_min_8": len(internal_ok) >= MIN_INTERNAL,
    }
    summary = {
        "exp": EXP,
        "umbrales": FALLBACK_THRESHOLDS,
        "entrenamiento_extra": "30 ejemplos de conversacion_retroalimentacion",
        "por_corrida": by_run,
        "contenido_130_tomadas_por_la_ruta_nueva": f"{len(taken)}/{len(corpus_130)}",
        "contenido_130_detalle": taken,
        "prueba_interna": f"{len(internal_ok)}/{len(internal_decisions)}",
        "prueba_interna_detalle": internal_decisions,
        "criterios": checks,
        "cumple": all(checks.values()),
        "llamadas_llm": 0,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    classifier.save(RESULTS_DIR / "router_conversacional.npz")
    answers.to_csv(RESULTS_DIR / "answers_con_fallback.csv", sep=";", index=False)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps({k: v for k, v in s.items() if k not in ("prueba_interna_detalle", "contenido_130_detalle")}, ensure_ascii=False, indent=1))
    for d in s["prueba_interna_detalle"]:
        print("  ", d["predicha"], d["confianza"], d["fallback"], "|", d["pregunta"])
