import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared.eval.data import load_questions  # noqa: E402
from shared.eval.grounding import abstained  # noqa: E402
from shared.eval.metrics import is_chunk_correct  # noqa: E402
from shared.settings import settings  # noqa: E402
from shared.tracking import log_metrics, tracked_run  # noqa: E402

EXP = "politica_respuestas_v1"
STAGE = "answer-policy"
RESULTS_DIR = REPO_ROOT / "experiments/answer-policy/results" / EXP
UNANSWERABLE_EXTRA = REPO_ROOT / "shared/eval/unanswerable"
CONCEPTUAL_SET = REPO_ROOT / "shared/eval/questions/preguntas_conceptuales.csv"
EXCLUDED_CONCEPTUAL = {"C21"}
BASE_PROMPT = "v1"
NEW_PROMPT = "v2"
RUNS_PER_PROMPT = 2
MAX_EXTRA_HALLUCINATIONS = 1

SYSTEM_QUESTIONS = REPO_ROOT / "experiments/system-questions/run.py"
_spec = importlib.util.spec_from_file_location("system_questions", SYSTEM_QUESTIONS)
system_questions = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(system_questions)


def answerable(question: dict) -> bool:

    return bool(question.get("gold_spans"))


def load_sets() -> dict[str, list[dict]]:

    real = load_questions()
    extra = load_questions(str(UNANSWERABLE_EXTRA))
    conceptual = pd.read_csv(CONCEPTUAL_SET, dtype=str)
    router = system_questions.load_sets()
    fuera = router["router"]
    fuera = fuera[(fuera["ruta"] == "fuera_de_alcance") & (fuera["split"] == "test")]

    return {
        "reales_135": [q | {"pregunta": q["question"]} for q in real],
        "sin_respuesta_extra": [q | {"pregunta": q["question"]} for q in extra],
        "conceptuales": conceptual.assign(question=conceptual["pregunta"]).to_dict("records"),
        "meta_prueba": router["meta_test"].to_dict("records"),
        "fuera_prueba": fuera[["id", "pregunta"]].to_dict("records"),
    }


def answer_block(pipeline, questions: list[dict], group: str, prompt: str, run: int) -> list[dict]:

    rows = []

    for q in questions:
        result = system_questions.run_with_retries(pipeline, q["pregunta"])
        rows.append({
            "grupo": group,
            "id": q["id"],
            "pregunta": q["pregunta"],
            "prompt": prompt,
            "corrida": run,
            "respuesta": result.answer,
            "estado": result.answer_status or ("no_se" if abstained(result.answer) else "respondida"),
            "estado_estructurado": result.answer_status is not None,
            "gold_recuperado": any(is_chunk_correct(c, q) for c in result.chunks) if answerable(q) else False,
            "tokens_entrada": result.tokens_in,
            "tokens_salida": result.tokens_out,
            "latencia_llm_ms": result.latencies_ms.get("llm"),
        })

    return rows


def generate(sets: dict[str, list[dict]]) -> pd.DataFrame:

    blocks = []
    t0 = time.perf_counter()
    plan = [(BASE_PROMPT, ("reales_135", "sin_respuesta_extra", "conceptuales"))]
    plan.append((NEW_PROMPT, ("reales_135", "sin_respuesta_extra", "conceptuales", "meta_prueba", "fuera_prueba")))

    for prompt, groups in plan:

        pipeline = system_questions.build_pipeline(prompt)
        system_questions.run_with_retries(pipeline, "calentamiento")

        for run in range(1, RUNS_PER_PROMPT + 1):
            path = RESULTS_DIR / f"answers_{prompt}_{run}.csv"

            if not path.exists():
                rows = []
                for group in groups:
                    rows += answer_block(pipeline, sets[group], group, prompt, run)
                pd.DataFrame(rows).to_csv(path, sep=";", index=False)
                print(f"{path.name} listo a los {time.perf_counter() - t0:.0f} s", flush=True)

            blocks.append(pd.read_csv(path, sep=";", keep_default_na=False))

    answers = pd.concat(blocks, ignore_index=True)
    answers["gold_recuperado"] = answers["gold_recuperado"].astype(str).eq("True")

    return answers


def judge(answers: pd.DataFrame, sets: dict[str, list[dict]]) -> pd.DataFrame:

    expected = {q["id"]: q["expected_answer"] for q in sets["reales_135"] + sets["sin_respuesta_extra"]}
    expected |= {q["id"]: q["que_debe_decir"] for q in sets["conceptuales"]}
    cache: dict[tuple[str, str], str | None] = {}
    verdicts = []

    for r in answers.itertuples():

        if r.id not in expected:
            verdicts.append(None)
            continue

        key = (r.id, r.respuesta)

        if key not in cache:
            cache[key] = system_questions.judge_one(r.pregunta, expected[r.id], r.respuesta)

        verdicts.append(cache[key])

    return answers.assign(veredicto=verdicts)


def ids_where(frame: pd.DataFrame, mask) -> list[str]:

    return sorted(frame[mask]["id"].tolist())


def metrics(frame: pd.DataFrame, answerable_ids: set[str]) -> dict:

    real = frame[frame["grupo"] == "reales_135"]
    has_answer = real[real["id"].isin(answerable_ids)]
    unanswerable = pd.concat([real[~real["id"].isin(answerable_ids)], frame[frame["grupo"] == "sin_respuesta_extra"]])
    false_negations = has_answer["veredicto"] == "abstencion"

    return {
        "correctas_115": int((has_answer["veredicto"] == "correcta").sum()),
        "parciales_115": int((has_answer["veredicto"] == "parcial").sum()),
        "incorrectas_115": int((has_answer["veredicto"] == "incorrecta").sum()),
        "falsas_negaciones_115": int(false_negations.sum()),
        "falsas_negaciones_con_gold_recuperado": int((false_negations & has_answer["gold_recuperado"]).sum()),
        "n_sin_respuesta": len(unanswerable),
        "abstenciones_correctas": int(unanswerable["veredicto"].isin(["abstencion", "correcta"]).sum()),
        "alucinaciones": int((unanswerable["veredicto"] == "incorrecta").sum()),
        "estado_invalido": int((frame["estado"] == "invalido").sum()),
        "ids": {
            "falsas_negaciones": ids_where(has_answer, false_negations),
            "alucinaciones": ids_where(unanswerable, unanswerable["veredicto"] == "incorrecta"),
            "incorrectas_115": ids_where(has_answer, has_answer["veredicto"] == "incorrecta"),
        },
    }


def conceptual_metrics(frame: pd.DataFrame, conceptual: pd.DataFrame) -> dict:

    rows = frame[(frame["grupo"] == "conceptuales") & ~frame["id"].isin(EXCLUDED_CONCEPTUAL)]
    rows = rows.merge(conceptual[["id", "esperado"]], on="id")
    good = rows["veredicto"].eq("correcta") | (rows["esperado"].eq("ausente") & rows["veredicto"].eq("abstencion"))
    rows = rows.assign(bien=good)

    return {
        "bien": f"{int(good.sum())}/{len(rows)}",
        "por_categoria": {cat: f"{int(g['bien'].sum())}/{len(g)}" for cat, g in rows.groupby("esperado")},
        "mal_por_categoria": {cat: sorted(g[~g["bien"]]["id"]) for cat, g in rows.groupby("esperado")},
    }


def noise(answers: pd.DataFrame, prompt: str) -> list[str]:

    table = answers[answers["prompt"] == prompt].pivot_table(index="id", columns="corrida", values="respuesta", aggfunc="first")

    return sorted(table[table.nunique(axis=1) > 1].index)


def decide(base: dict, new: dict) -> dict:

    checks = {
        "alucinaciones_max_base_mas_1": new["alucinaciones"] <= base["alucinaciones"] + MAX_EXTRA_HALLUCINATIONS,
        "correctas_115_no_bajan": new["correctas_115"] >= base["correctas_115"],
        "menos_falsas_negaciones": new["falsas_negaciones_115"] < base["falsas_negaciones_115"],
    }

    return {"criterios": checks, "cumple": all(checks.values())}


def main() -> dict:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "summary.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    sets = load_sets()
    answers = judge(generate(sets), sets)
    answers.to_csv(RESULTS_DIR / "answers_juzgadas.csv", sep=";", index=False)

    answerable_ids = {q["id"] for q in sets["reales_135"] if answerable(q)}
    conceptual = pd.DataFrame(sets["conceptuales"])
    by_run = {}

    for run in range(1, RUNS_PER_PROMPT + 1):
        frame = answers[answers["corrida"] == run]
        base = metrics(frame[frame["prompt"] == BASE_PROMPT], answerable_ids)
        new = metrics(frame[frame["prompt"] == NEW_PROMPT], answerable_ids)
        by_run[str(run)] = {
            "base": base,
            "nuevo": new,
            "conceptuales_base": conceptual_metrics(frame[frame["prompt"] == BASE_PROMPT], conceptual),
            "conceptuales_nuevo": conceptual_metrics(frame[frame["prompt"] == NEW_PROMPT], conceptual),
            "decision": decide(base, new),
        }

    new_rows = answers[(answers["prompt"] == NEW_PROMPT) & answers["grupo"].isin(["reales_135", "sin_respuesta_extra", "conceptuales"])]
    base_rows = answers[answers["prompt"] == BASE_PROMPT]
    summary = {
        "exp": EXP,
        "modelo": system_questions.ANSWER_MODEL,
        "juez": settings.llm_model_judge,
        "semilla": system_questions.SEED,
        "ruido": {"base": noise(answers, BASE_PROMPT), "nuevo": noise(answers, NEW_PROMPT)},
        "estados_nuevo": new_rows.groupby("corrida")["estado"].value_counts().unstack(fill_value=0).to_dict(orient="index"),
        "costo": {
            "tokens_entrada_p50_base": float(base_rows["tokens_entrada"].median()),
            "tokens_entrada_p50_nuevo": float(new_rows["tokens_entrada"].median()),
            "tokens_salida_p50_base": float(base_rows["tokens_salida"].median()),
            "tokens_salida_p50_nuevo": float(new_rows["tokens_salida"].median()),
            "latencia_llm_p50_base_ms": float(base_rows["latencia_llm_ms"].median()),
            "latencia_llm_p50_nuevo_ms": float(new_rows["latencia_llm_ms"].median()),
        },
        "por_corrida": by_run,
        "se_adopta": all(r["decision"]["cumple"] for r in by_run.values()),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    params = {"modelo_generacion": system_questions.ANSWER_MODEL, "juez": settings.llm_model_judge, "prompt_base": BASE_PROMPT}

    for prompt, key in ((BASE_PROMPT, "base"), (NEW_PROMPT, "nuevo")):
        with tracked_run(STAGE, f"{EXP}-{prompt}", params | {"prompt": prompt}):
            for run, part in by_run.items():
                log_metrics({f"{k}_corrida{run}": v for k, v in part[key].items() if isinstance(v, int)})

    return summary


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1, default=str))
