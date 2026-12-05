import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared.eval.data import load_questions  # noqa: E402
from shared.router import RouteClassifier  # noqa: E402

EXP = "segunda_oportunidad_v1_texto"
RESULTS_DIR = REPO_ROOT / "experiments/router-fallback-v1/results" / EXP
V1_PHRASE = "No lo sé según el contexto proporcionado."
POLICY = REPO_ROOT / "experiments/answer-policy/results/politica_respuestas_v1"
SYSTEM = REPO_ROOT / "experiments/system-questions/results/preguntas_sistema_v1"
FALLBACK = REPO_ROOT / "experiments/router-fallback/results/segunda_oportunidad_v1"


def load_module(name: str, path: Path):

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


fallback = load_module("router_fallback", REPO_ROOT / "experiments/router-fallback/run.py")


def unanswerable_42() -> set[str]:

    return fallback._file_ids() | {q["id"] for q in load_questions(str(fallback.UNANSWERABLE_EXTRA))}


def validate() -> dict:

    stored = pd.read_csv(FALLBACK / "answers_con_ruta.csv", sep=";", keep_default_na=False)
    stored["redirigida"] = stored["redirigida"].astype(str).eq("True")
    expected = json.loads((FALLBACK / "summary.json").read_text(encoding="utf-8"))["por_corrida"]
    got = {str(run): fallback.evaluate(frame, unanswerable_42()) for run, frame in stored.groupby("corrida")}
    keys = (("sin_respuesta_42", "redirigidas"), ("meta_y_fuera", "redirigidas_bien"), ("reales_135", "redirigidas"))
    same = all(got[r][a][b] == expected[r][a][b] for r in expected for a, b in keys)

    return {"reproduce_el_n10": same, "llamadas_llm": 0}


def v1_answers() -> pd.DataFrame:

    frames = []

    for run in (1, 2):
        policy = pd.read_csv(POLICY / f"answers_v1_{run}.csv", sep=";", keep_default_na=False)
        frames.append(policy[policy["grupo"].isin(["reales_135", "sin_respuesta_extra"])][["grupo", "id", "pregunta", "corrida", "respuesta"]])
        system = pd.read_csv(SYSTEM / f"answers_prueba_v1_{run}.csv", sep=";", keep_default_na=False)
        meta = system[system["grupo"] == "meta_test"][["id", "pregunta", "corrida", "respuesta"]].assign(grupo="meta_prueba")
        frames.append(meta)

    answers = pd.concat(frames, ignore_index=True)

    return answers.assign(estado=["no_se" if r.strip() == V1_PHRASE else "respondida" for r in answers["respuesta"]])


def main() -> dict:

    summary_path = RESULTS_DIR / "summary.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    validation = validate()
    summary = {"exp": EXP, "frase_v1": V1_PHRASE, "validacion": validation}

    if not validation["reproduce_el_n10"]:
        summary |= {"detenido_en": "validación del evaluador", "cumple": False}
    else:
        classifier = RouteClassifier.load(FALLBACK / "router_reentrenado.npz")
        routed = fallback.with_routes(v1_answers(), classifier)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        routed.to_csv(RESULTS_DIR / "answers_con_ruta.csv", sep=";", index=False)
        by_run = {str(run): fallback.evaluate(frame, unanswerable_42()) for run, frame in routed.groupby("corrida")}
        summary |= {
            "por_corrida": by_run,
            "faltan": "respuestas v1 de las 12 fuera de alcance de prueba: solo existen con v2; la regla 2 se evalúa con las 15 meta",
            "cumple": all(r["cumple"] for r in by_run.values()),
            "detenido_en": "reevaluación completa sin LLM",
        }

    summary["llamadas_llm"] = 0
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps({k: v for k, v in s.items() if k != "por_corrida"}, ensure_ascii=False, indent=1))
    for run, r in s.get("por_corrida", {}).items():
        print(run, {k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if not a.startswith("detalle") and a not in ("fallos", "sin_no_se")}) for k, v in r.items() if k != "otras_sin_respuesta_de_las_135"})
        print("   fallos meta:", [(f["id"], f["ruta_ganadora"], f["confianza"]) for f in r["meta_y_fuera"]["fallos"]])
        print("   135 redirigidas:", [(f["id"], f["ruta_ganadora"], f["confianza"]) for f in r["reales_135"]["detalle_redirigidas"]])
        print("   42 redirigidas:", [(f["id"], f["ruta_ganadora"]) for f in r["sin_respuesta_42"]["detalle_redirigidas"]])
