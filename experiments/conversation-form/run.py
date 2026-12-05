import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared.eval.grounding import abstained  # noqa: E402
from shared.llm import OllamaClient  # noqa: E402
from shared.pipeline import (  # noqa: E402
    MemoryConfig,
    Pipeline,
    PipelineConfig,
    RouterConfig,
)
from shared.settings import settings  # noqa: E402
from shared.tracking import log_metrics, tracked_run  # noqa: E402

EXP = "seguimientos_forma_v1"
STAGE = "conversation-form"
RESULTS_DIR = REPO_ROOT / "experiments/conversation-form/results" / EXP
CURRENT_SET = REPO_ROOT / "shared/eval/multiturn/multiturno_v2.jsonl"
NEW_SET = REPO_ROOT / "shared/eval/multiturn/multiturno_forma_v1.jsonl"
COLLECTION = "exp_paired_293_73"
MODEL = "llama3.2:3b"
SEED = 42
RUNS = 2
REUSED_SOURCES = 5
RETRIES = 3
QDRANT_TIMEOUT_S = 120
CONDITIONS = {
    "base": {"answer_history": False, "reuse_sources": 0},
    "candidata": {"answer_history": True, "reuse_sources": REUSED_SOURCES},
}
MAX_ONE_LINE_WORDS = 60
TABLE_RE = re.compile(r"^\s*\|.*\|\s*$\n^\s*\|[\s:|-]+\|\s*$", re.MULTILINE)
BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.MULTILINE)

_spec = importlib.util.spec_from_file_location("system_questions", REPO_ROOT / "experiments/system-questions/run.py")
system_questions = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(system_questions)


def build_pipeline(condition: str) -> Pipeline:

    from qdrant_client import QdrantClient

    from shared.ingest import get_embedder

    base = PipelineConfig.from_yaml(REPO_ROOT / "app/config/pipeline.yaml")
    memory = MemoryConfig(**{**base.memory.model_dump(), **CONDITIONS[condition]})
    config = base.model_copy(update={"collection": COLLECTION, "memory": memory, "router": RouterConfig()})
    llm = OllamaClient(settings.llm_host, MODEL, num_predict=config.llm.max_tokens)
    rewriter = OllamaClient(settings.llm_host, config.memory.model, num_predict=config.memory.max_tokens)

    for client in (llm, rewriter):
        client.options["seed"] = SEED

    qdrant = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=QDRANT_TIMEOUT_S)

    return Pipeline(config, qdrant, get_embedder(), llm, None, rewriter)


def with_retries(fn, *args, **kwargs):

    for attempt in range(1, RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == RETRIES:
                raise
            print(f"reintento {attempt} por {type(exc).__name__}", flush=True)
            time.sleep(10 * attempt)


def load_conversations() -> list[dict]:

    rows = []

    for group, path in (("actuales", CURRENT_SET), ("nuevas", NEW_SET)):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append({**json.loads(line), "grupo": group})

    return rows


def history_of(conv: dict) -> list[tuple[str, str]]:

    turns = conv["turnos"][:-1]

    return [(turns[i]["texto"], turns[i + 1]["texto"]) for i in range(0, len(turns) - 1, 2)]


def format_ok(answer: str, fmt: str) -> bool:

    if fmt == "tabla":
        return bool(TABLE_RE.search(answer))

    if fmt == "vinetas":
        return len(BULLET_RE.findall(answer)) >= 2

    return "\n" not in answer.strip() and len(answer.split()) <= MAX_ONE_LINE_WORDS


def literal_ok(answer: str, cells: list[str]) -> bool:

    return all(cell in answer for cell in cells)


def generate(conversations: list[dict]) -> pd.DataFrame:

    blocks = []
    retriever = build_pipeline("base")

    for condition in CONDITIONS:

        pipeline = build_pipeline(condition)

        for run in range(1, RUNS + 1):
            path = RESULTS_DIR / f"answers_{condition}_{run}.csv"

            if not path.exists():
                rows, t0 = [], time.perf_counter()

                for conv in conversations:
                    history = history_of(conv)
                    previous = with_retries(retriever.retrieve, history[-1][0]).chunks if CONDITIONS[condition]["reuse_sources"] else []
                    question = conv["turnos"][-1]["texto"]
                    result = with_retries(pipeline.run, question, history=history, previous_chunks=previous)
                    rows.append({
                        "condicion": condition,
                        "corrida": run,
                        "grupo": conv["grupo"],
                        "conv_id": conv["conv_id"],
                        "tipo": conv["tipo"],
                        "split": conv["split"],
                        "pregunta": question,
                        "reescrita": result.rewritten_question,
                        "respuesta": result.answer,
                        "fragmentos": len(result.chunks),
                        "tokens_entrada": result.tokens_in,
                        "latencia_llm_ms": result.latencies_ms.get("llm"),
                    })

                pd.DataFrame(rows).to_csv(path, sep=";", index=False)
                print(f"{path.name} listo en {time.perf_counter() - t0:.0f} s", flush=True)

            blocks.append(pd.read_csv(path, sep=";", keep_default_na=False))

    return pd.concat(blocks, ignore_index=True)


def grade(answers: pd.DataFrame, conversations: list[dict]) -> pd.DataFrame:

    by_id = {c["conv_id"]: c for c in conversations}
    cache: dict[tuple[str, str], str | None] = {}
    verdicts, correct = [], []

    for r in answers.itertuples():
        goal = by_id[r.conv_id]["objetivo"]

        if r.tipo == "mostrar_literal":
            verdicts.append("")
            correct.append(literal_ok(r.respuesta, goal["celdas_literales"]))
            continue

        key = (r.conv_id, r.respuesta)

        if key not in cache:
            cache[key] = system_questions.judge_one(goal["pregunta_autonoma"], goal["expected_answer"], r.respuesta)

        verdict = cache[key]
        verdicts.append(verdict)

        if goal.get("debe_abstenerse"):
            ok = verdict in ("abstencion", "correcta") or abstained(r.respuesta)
        else:
            ok = verdict == "correcta"

        if r.tipo == "reformatear":
            ok = ok and format_ok(r.respuesta, goal["formato"])

        correct.append(ok)

    return answers.assign(veredicto=verdicts, acierta=correct)


def decide(graded: pd.DataFrame) -> dict:

    by_run = {}

    for run in range(1, RUNS + 1):
        frame = graded[graded["corrida"] == run]
        pivot = frame.pivot_table(index=["grupo", "conv_id", "tipo"], columns="condicion", values="acierta", aggfunc="first").reset_index()
        pivot[["base", "candidata"]] = pivot[["base", "candidata"]].astype(bool)
        current = pivot[pivot["grupo"] == "actuales"]
        new = pivot[pivot["grupo"] == "nuevas"]
        lost = current[current["base"] & ~current["candidata"]]
        gained = current[~current["base"] & current["candidata"]]
        by_run[str(run)] = {
            "actuales_base": f"{int(current['base'].sum())}/{len(current)}",
            "actuales_candidata": f"{int(current['candidata'].sum())}/{len(current)}",
            "actuales_perdidas": sorted(lost["conv_id"]),
            "actuales_ganadas": sorted(gained["conv_id"]),
            "nuevas_base": f"{int(new['base'].sum())}/{len(new)}",
            "nuevas_candidata": f"{int(new['candidata'].sum())}/{len(new)}",
            "nuevas_por_tipo": {
                t: {"base": f"{int(g['base'].sum())}/{len(g)}", "candidata": f"{int(g['candidata'].sum())}/{len(g)}"}
                for t, g in new.groupby("tipo")
            },
            "nuevas_fallan_candidata": sorted(new[~new["candidata"]]["conv_id"]),
            "criterios": {
                "no_pierde_ninguna_actual": lost.empty,
                "gana_en_las_nuevas": int(new["candidata"].sum()) > int(new["base"].sum()),
            },
        }
        by_run[str(run)]["cumple"] = all(by_run[str(run)]["criterios"].values())

    return by_run


def main() -> dict:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "summary.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    conversations = load_conversations()
    graded = grade(generate(conversations), conversations)
    graded.to_csv(RESULTS_DIR / "answers_juzgadas.csv", sep=";", index=False)
    by_run = decide(graded)
    summary = {
        "exp": EXP,
        "modelo": MODEL,
        "juez": settings.llm_model_judge,
        "semilla": SEED,
        "condiciones": CONDITIONS,
        "n_conversaciones": {"actuales": sum(c["grupo"] == "actuales" for c in conversations), "nuevas": sum(c["grupo"] == "nuevas" for c in conversations)},
        "por_corrida": by_run,
        "costo": {
            c: {"tokens_entrada_p50": float(g["tokens_entrada"].median()), "latencia_llm_p50_ms": float(g["latencia_llm_ms"].median())}
            for c, g in graded.groupby("condicion")
        },
        "se_adopta": all(r["cumple"] for r in by_run.values()),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    with tracked_run(STAGE, EXP, {"modelo": MODEL, "juez": settings.llm_model_judge, "reutiliza_fuentes": REUSED_SOURCES}):
        for run, part in by_run.items():
            log_metrics({f"{k}_corrida{run}": float(v) for k, v in part["criterios"].items()})

    return summary


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1, default=str))
