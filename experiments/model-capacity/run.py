import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

EXP = "piloto_8b_v1"
RESULTS_DIR = REPO_ROOT / "experiments/model-capacity/results" / EXP
MODEL = "llama3.1:8b-instruct-q4_K_M"
PROMPTS = ("v1", "v2b")
CASES = ("q125", "q133", "q011", "q044", "q083")
POLICY_SUMMARY = REPO_ROOT / "experiments/answer-policy/results/politica_respuestas_v1/summary.json"


def load_module(name: str, path: Path):

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


policy = load_module("answer_policy", REPO_ROOT / "experiments/answer-policy/run.py")
status = load_module("answer_status", REPO_ROOT / "experiments/answer-status/run.py")


def validate_evaluator() -> dict:

    sets = policy.load_sets()
    answerable = {q["id"] for q in sets["reales_135"] if policy.answerable(q)}
    base = status.base_answers()
    expected = json.loads(POLICY_SUMMARY.read_text(encoding="utf-8"))["por_corrida"]["1"]["base"]
    got = policy.metrics(base[base["corrida"] == 1], answerable)
    keys = ("correctas_115", "falsas_negaciones_115", "alucinaciones")

    return {"esperado": {k: expected[k] for k in keys}, "recalculado": {k: got[k] for k in keys}, "valido": all(expected[k] == got[k] for k in keys)}


def main() -> dict:

    summary_path = RESULTS_DIR / "summary.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    validation = validate_evaluator()

    if not validation["valido"]:
        return {"validacion": validation, "detenido_en": "validación del evaluador", "llamadas_llm": 0}

    sets = policy.load_sets()
    by_id = {q["id"]: q for q in sets["reales_135"] + sets["sin_respuesta_extra"]}
    policy.system_questions.ANSWER_MODEL = MODEL
    rows, calls = [], 0

    for prompt in PROMPTS:
        pipeline = policy.system_questions.build_pipeline(prompt)
        rows += policy.answer_block(pipeline, [by_id[c] for c in CASES], "reales_135", prompt, 1)
        calls += len(CASES)

    answers = pd.DataFrame(rows)
    judged = policy.judge(answers, sets)
    calls += judged["respuesta"].nunique()
    small = pd.concat([
        pd.read_csv(policy.RESULTS_DIR / "answers_juzgadas.csv", sep=";", keep_default_na=False).query("prompt == 'v1' and corrida == 1"),
        pd.read_csv(status.RESULTS_DIR / "answers_juzgadas.csv", sep=";", keep_default_na=False).query("prompt == 'v2b' and corrida == 1"),
    ])
    small = small[small["id"].isin(CASES)].set_index(["prompt", "id"])["veredicto"]
    judged["veredicto_3b"] = [small.get((r.prompt, r.id)) for r in judged.itertuples()]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    judged.to_csv(RESULTS_DIR / "answers_juzgadas.csv", sep=";", index=False)
    summary = {
        "exp": EXP,
        "modelo": MODEL,
        "casos": list(CASES),
        "validacion": validation,
        "detenido_en": "piloto completo (no sirve para adoptar)",
        "llamadas_llm": int(calls),
        "veredictos": judged[["prompt", "id", "veredicto_3b", "veredicto", "respuesta"]].to_dict("records"),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    return summary


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1))
