import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared.eval.data import load_questions  # noqa: E402
from shared.prompts import chunk_block  # noqa: E402

EXP = "calibracion_v1"
PHASE = "acuerdo"
RESULTS_DIR = REPO_ROOT / "experiments/judge-calibration/results" / EXP
POLICY_ANSWERS = REPO_ROOT / "experiments/answer-policy/results/politica_respuestas_v1/answers_juzgadas.csv"
STATUS_ANSWERS = REPO_ROOT / "experiments/answer-status/results/estado_binario_v1/answers_juzgadas.csv"
UNANSWERABLE_EXTRA = REPO_ROOT / "shared/eval/unanswerable"
SEED = 42
PER_STRATUM = 10
MIN_AGREEMENT = 27
STRATA = {"correcta": "correcta", "falsa_negacion": "falsa_negacion", "alucinacion": "alucinacion"}
LABELS = ("correcta", "parcial", "falsa_negacion", "alucinacion", "abstencion_correcta")


def load_module(name: str, path: Path):

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def candidates() -> pd.DataFrame:

    questions = {q["id"]: q for q in load_questions() + load_questions(str(UNANSWERABLE_EXTRA))}
    answerable = {qid for qid, q in questions.items() if q.get("gold_spans")}
    policy = pd.read_csv(POLICY_ANSWERS, sep=";", keep_default_na=False)
    status = pd.read_csv(STATUS_ANSWERS, sep=";", keep_default_na=False)
    frame = pd.concat([policy[policy["prompt"] == "v1"], status[status["prompt"] == "v2b"]])
    frame = frame[frame["grupo"].isin(["reales_135", "sin_respuesta_extra"])].drop_duplicates(["prompt", "id", "respuesta"])
    has_answer = frame["id"].isin(answerable)
    stratum = pd.Series("", index=frame.index)
    stratum[has_answer & (frame["veredicto"] == "correcta")] = "correcta"
    stratum[has_answer & (frame["veredicto"] == "abstencion")] = "falsa_negacion"
    stratum[~has_answer & (frame["veredicto"] == "incorrecta")] = "alucinacion"
    frame = frame.assign(estrato=stratum)
    frame = frame[frame["estrato"] != ""]
    frame["gold_span"] = [" || ".join(questions[i].get("gold_spans") or []) for i in frame["id"]]
    frame["respuesta_esperada"] = [questions[i]["expected_answer"] for i in frame["id"]]

    return frame


def export() -> dict:

    frame = candidates()
    sample = pd.concat(
        [g.sample(n=PER_STRATUM, random_state=SEED) for _, g in frame.groupby("estrato")]
    ).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample["caso"] = [f"J{i:02d}" for i in range(1, len(sample) + 1)]

    system_questions = load_module("system_questions", REPO_ROOT / "experiments/system-questions/run.py")
    pipeline = system_questions.build_pipeline("v1")
    fragments = []

    for question in sample["pregunta"]:
        chunks = pipeline.retrieve(question).chunks
        fragments.append("\n\n".join(f"[{i}] {chunk_block(c)}" for i, c in enumerate(chunks, 1)))

    to_label = sample.assign(fragmentos_vistos=fragments, veredicto_humano="")[
        ["caso", "id", "pregunta", "respuesta", "fragmentos_vistos", "gold_span", "respuesta_esperada", "veredicto_humano"]
    ].rename(columns={"respuesta": "respuesta_modelo"})
    judge = sample[["caso", "id", "prompt", "corrida", "veredicto", "estrato"]].rename(columns={"veredicto": "veredicto_juez"})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    to_label.to_csv(RESULTS_DIR / "calibracion_juez.csv", sep=";", index=False)
    judge.to_csv(RESULTS_DIR / "veredictos_juez.csv", sep=";", index=False)

    return {"casos": len(to_label), "por_estrato": judge["estrato"].value_counts().to_dict(), "por_prompt": judge["prompt"].value_counts().to_dict(), "llamadas_llm": 0}


def agreement() -> dict:

    labels = pd.read_csv(RESULTS_DIR / "calibracion_juez_final.csv", sep=";", keep_default_na=False)
    judge = pd.read_csv(RESULTS_DIR / "veredictos_juez.csv", sep=";", keep_default_na=False)
    merged = labels.merge(judge, left_on=["caso_original", "id"], right_on=["caso", "id"], suffixes=("", "_juez"))

    if len(merged) != len(labels) or not merged["veredicto_humano"].isin(LABELS).all():
        raise SystemExit("Faltan casos o hay veredictos humanos no válidos.")

    agree = merged["veredicto_humano"] == merged["estrato"]
    summary = {
        "acuerdo": f"{int(agree.sum())}/{len(merged)}",
        "por_estrato": {s: f"{int(agree[merged['estrato'] == s].sum())}/{int((merged['estrato'] == s).sum())}" for s in STRATA},
        "desacuerdos": merged[~agree][["caso", "caso_original", "id", "estrato", "veredicto_humano", "motivo"]].to_dict("records"),
        "minimo": MIN_AGREEMENT,
        "el_juez_sirve": int(agree.sum()) >= MIN_AGREEMENT,
        "llamadas_llm": 0,
    }
    (RESULTS_DIR / "acuerdo.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    return summary


if __name__ == "__main__":
    print(json.dumps(export() if PHASE == "exportar" else agreement(), ensure_ascii=False, indent=1))
