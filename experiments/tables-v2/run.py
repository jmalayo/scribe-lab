import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared import tables  # noqa: E402
from shared.settings import settings  # noqa: E402
from shared.tracking import log_metrics, tracked_run  # noqa: E402

EXP = "tablas_v2_listas"
STAGE = "tables-v2"
ADJUSTMENT = "preseleccion_5"
SHORTLIST_SIZE = 5
RESULTS_DIR = REPO_ROOT / "experiments/tables-v2/results" / EXP
RECORDS = REPO_ROOT / "corpus_demo/tablas/music-tagger.json"
MIN_CELL_ACCURACY = 0.90
PILOT_IDS = ("T01", "T05", "T07", "T13", "T14")
TABLE_TRAIN_IDS = ("T01", "T03", "T05", "T07", "T09", "T11", "T13")
ABSENT_TABLES = ("T13", "T14")
WRONG_VALUE = "999.999 inventado"
SOURCE_WITHOUT_TABLE = "async-music-fetch-engine-README.md"
ALL = "*"
GOLD = {
    "T01": ("music-tagger-benchmark#1", ["Reloj de pared total", "Tiempo real por canción"], ALL, [], []),
    "T02": ("music-tagger-benchmark#2", ["Reloj de pared total", "Duración promedio"], ALL, [], []),
    "T03": ("music-tagger-benchmark#4", ["Spearman", "Desvío medio"], ALL, [], []),
    "T04": ("music-tagger-benchmark#6", ["Con `perc_ratio`", "Sin `perc_ratio`"], ALL, [], []),
    "T05": ("music-tagger-benchmark#8", ["n"], ALL, [], []),
    "T06": ("tagger-music-genesis#1", ["Accuracy"], ALL, [], []),
    "T07": ("fewshot-resultados#1", ["Estado"], ALL, [], []),
    "T08": ("async-music-fetch-engine-README#lista2", ["detalle"], ALL, [], []),
    "T09": ("async-music-fetch-engine-README#lista1", ["detalle"], ALL, [], []),
    "T10": ("fewshot-resultados#2", ["n", "Silhouette"], ALL, [], []),
    "T11": ("music-tagger-benchmark#5", ["Importancia"], ALL, [], []),
    "T12": ("music-tagger-benchmark#8", ["n", "Recall", "Precisión", "F1"], ALL, [], []),
    "T13": ("music-tagger-benchmark#6", ["Sin `perc_ratio`"], ALL, ["XGBoost"], []),
    "T14": (tables.NONE_TABLE, [], [], ["Nova Micro", "Nova Lite"], ["Costo por consulta"]),
}


def load_module(name: str, path: Path):

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


e5 = load_module("corpus_routes", REPO_ROOT / "experiments/corpus-routes/run.py")


class CountingLLM:

    def __init__(self, llm):
        self.llm = llm
        self.calls = 0

    def chat(self, messages, json_format=False):
        self.calls += 1
        return self.llm.chat(messages, json_format)


def evaluate(table_id: str, spec: dict, built: dict, documents: dict[str, str]) -> dict:

    exp_cols = spec["columnas"][1:]
    gen_cols = built["columnas"][1:]
    gen_rows = built["filas"]
    row_map = e5.greedy_match(
        [r[0] for r in spec["filas"]],
        [r["fila"].replace("`", "").replace("*", "") for r in gen_rows],
        lambda a, b: e5.similarity(a, b) + 1 if e5.row_label_matches(a, b) else 0,
    )

    def expected_value(value: str) -> str:
        return tables.NOT_FOUND if value.lower() == tables.NOT_FOUND else value

    def agreement(k: int, j: int) -> float:
        hits = sum(
            e5.cell_correct(expected_value(spec["filas"][i][k + 1]), tables.shown_value(gen_rows[g]["celdas"][j]))
            for i, g in row_map.items()
        )
        return hits + e5.similarity(exp_cols[k], gen_cols[j]) / 10

    col_map = e5.greedy_match(list(range(len(exp_cols))), list(range(len(gen_cols))), agreement)
    cells = []

    for i, exp_row in enumerate(spec["filas"]):
        for k, raw in enumerate(exp_row[1:]):
            gen_row = gen_rows[row_map[i]] if i in row_map else None
            gen_cell = gen_row["celdas"][col_map[k]] if gen_row is not None and k in col_map else None
            shown = tables.shown_value(gen_cell) if gen_cell else ""
            cells.append({
                "tabla": table_id,
                "fila_esperada": exp_row[0],
                "columna_esperada": exp_cols[k],
                "esperado": expected_value(raw),
                "fila_generada": gen_row["fila"] if gen_row else "",
                "columna_generada": gen_cols[col_map[k]] if k in col_map else "",
                "mostrado": shown,
                "estado": gen_cell["estado"] if gen_cell else "sin_celda",
                "motivo": gen_cell["motivo"] if gen_cell else ("fila_faltante" if gen_row is None else "columna_faltante"),
                "correcta": e5.cell_correct(expected_value(raw), shown) if gen_cell else False,
            })

    shown_cells = [c for r in gen_rows for c in r["celdas"]]

    return {
        "celdas": cells,
        "inventadas": [c["valor"] for c in shown_cells if e5.invented(c, documents)],
        "filas_faltantes": [spec["filas"][i][0] for i in range(len(spec["filas"])) if i not in row_map],
    }


def as_built(spec: dict, values, document: str) -> dict:

    rows = []

    for row in spec["filas"]:
        cells = []
        for column, value in zip(spec["columnas"][1:], row[1:], strict=False):
            shown = values(value)
            state = "no_encontrado" if shown.lower() == tables.NOT_FOUND else "verificada"
            cells.append({"columna": column, "valor": shown, "cita": shown, "estado": state, "motivo": "", "documento": document})
        rows.append({"fila": row[0], "celdas": cells})

    return {"columnas": spec["columnas"], "filas": rows}


def gold_parts(record: dict | None, gold: tuple) -> dict:

    _, columns, rows, absent_rows, absent_columns = gold
    headers = record["encabezados"][1:] if record else []

    return {
        "columnas": [h for h in headers if any(c.lower() in h.lower() for c in columns)],
        "filas": [r[0] for r in record["filas"]] if record and rows == ALL else rows,
        "filas_ausentes": absent_rows,
        "columnas_ausentes": absent_columns,
    }


def score(results: dict[str, dict]) -> dict:

    cells = [c for r in results.values() for c in r["celdas"]]
    absent = [c for c in cells if c["tabla"] in ABSENT_TABLES and c["esperado"] == tables.NOT_FOUND]

    return {
        "celdas_correctas": f"{sum(c['correcta'] for c in cells)}/{len(cells)}",
        "por_tabla": {t: f"{sum(c['correcta'] for c in r['celdas'])}/{len(r['celdas'])}" for t, r in results.items()},
        "inventadas": {t: r["inventadas"] for t, r in results.items() if r["inventadas"]},
        "no_encontrado_T13_T14": f"{sum(c['correcta'] for c in absent)}/{len(absent)}",
    }


def validate(expected: dict, records: dict, chunks_by_document: dict, documents: dict) -> dict:

    sources = {t: records[g[0]]["documento"] if g[0] in records else SOURCE_WITHOUT_TABLE for t, g in GOLD.items()}
    perfect = {t: evaluate(t, s, as_built(s, lambda v: v, sources[t]), documents) for t, s in expected.items()}
    wrong = {t: evaluate(t, s, as_built(s, lambda v: "1" if v.lower() == tables.NOT_FOUND else WRONG_VALUE, sources[t]), documents) for t, s in expected.items()}
    ceiling = {}

    for table_id, spec in expected.items():
        record = records.get(GOLD[table_id][0])
        built = tables.assemble(record, gold_parts(record, GOLD[table_id]), chunks_by_document.get(record["documento"], []) if record else [])
        ceiling[table_id] = evaluate(table_id, spec, built, documents)

    total = sum(len(r["celdas"]) for r in ceiling.values())
    reachable = sum(c["correcta"] for r in ceiling.values() for c in r["celdas"])

    return {
        "esperadas_como_respuesta": score(perfect),
        "respuesta_erronea": score(wrong),
        "techo_con_seleccion_correcta": score(ceiling),
        "techo_detalle_fallos": [c for r in ceiling.values() for c in r["celdas"] if not c["correcta"]],
        "techo_alcanza_la_regla": reachable >= MIN_CELL_ACCURACY * total,
        "celdas_minimas": int(-(-MIN_CELL_ACCURACY * total // 1)),
        "celdas_alcanzables": reachable,
        "celdas_totales": total,
    }


def run_llm(expected: dict, records: dict, chunks_by_document: dict, documents: dict, total: int) -> dict:

    llm = CountingLLM(e5.build_llm("tablas"))
    allowed_errors = total - int(-(-MIN_CELL_ACCURACY * total // 1))
    order = [*PILOT_IDS, *(t for t in expected if t not in PILOT_IDS)]
    results, built_rows, stop = {}, [], None

    for n, table_id in enumerate(order, 1):
        built = tables.build_table_from_records(llm, list(records.values()), chunks_by_document, expected[table_id]["pedido"], SHORTLIST_SIZE if ADJUSTMENT == "preseleccion_5" else None)
        results[table_id] = evaluate(table_id, expected[table_id], built, documents)
        built_rows.append({"tabla": table_id, "pedido": expected[table_id]["pedido"], "tabla_elegida": built["tabla"], "seleccion": json.dumps(built["seleccion"], ensure_ascii=False), "markdown": built["markdown"]})
        errors = sum(not c["correcta"] for r in results.values() for c in r["celdas"])
        invented = any(r["inventadas"] for r in results.values())
        absent_bad = any(not c["correcta"] for t in ABSENT_TABLES if t in results for c in results[t]["celdas"] if c["esperado"] == tables.NOT_FOUND)
        print(f"{table_id}: {sum(c['correcta'] for c in results[table_id]['celdas'])}/{len(results[table_id]['celdas'])}, errores acumulados {errors}, llamadas {llm.calls}", flush=True)

        if n == len(PILOT_IDS) and all(sum(c["correcta"] for c in results[t]["celdas"]) == 0 for t in PILOT_IDS):
            stop = "piloto: 0/5 tablas con alguna celda correcta"
            break

        if errors > allowed_errors or invented or absent_bad:
            stop = f"corte: errores {errors} > {allowed_errors} permitidos" if errors > allowed_errors else ("corte: celda inventada" if invented else "corte: «no encontrado» mal en T13/T14")
            break

    suffix = f"_{ADJUSTMENT}" if ADJUSTMENT else ""
    pd.DataFrame(built_rows).to_csv(RESULTS_DIR / f"tablas_generadas{suffix}.csv", sep=";", index=False)
    pd.DataFrame([c for r in results.values() for c in r["celdas"]]).to_csv(RESULTS_DIR / f"tablas_celdas{suffix}.csv", sep=";", index=False)

    return {"llamadas_llm": llm.calls, "detenido_en": stop or "corrida completa", "tablas_corridas": list(results), **score(results)}


def main() -> dict:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / f"summary{'_' + ADJUSTMENT if ADJUSTMENT else ''}.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP o ADJUSTMENT para no sobrescribir resultados.")

    t0 = time.perf_counter()
    documents = e5.load_documents()
    records = {r["id"]: r for r in json.loads(RECORDS.read_text(encoding="utf-8"))}
    chunks = e5.load_chunks(e5.qdrant())
    chunks_by_document = {}

    for c in chunks:
        chunks_by_document.setdefault(c["document"], []).append(c)

    expected = e5.parse_expected_tables()
    validation = validate(expected, records, chunks_by_document, documents)
    evaluator_ok = validation["esperadas_como_respuesta"]["celdas_correctas"].split("/")[0] == str(validation["celdas_totales"]) and validation["respuesta_erronea"]["celdas_correctas"].startswith("0/")
    summary = {"exp": EXP, "ajuste": ADJUSTMENT, "modelo": e5.MODEL, "validacion_sin_llm": validation, "evaluador_valido": evaluator_ok}

    if not evaluator_ok:
        summary |= {"detenido_en": "validación del evaluador", "llamadas_llm": 0, "cumple": False}
    elif not validation["techo_alcanza_la_regla"]:
        summary |= {"detenido_en": "techo con selección correcta por debajo de la regla", "llamadas_llm": 0, "cumple": False}
    else:
        result = run_llm(expected, records, chunks_by_document, documents, validation["celdas_totales"])
        correct, total = (int(x) for x in result["celdas_correctas"].split("/"))
        summary |= {
            "corrida": result,
            "llamadas_llm": result["llamadas_llm"],
            "detenido_en": result["detenido_en"],
            "cumple": result["detenido_en"] == "corrida completa" and correct >= MIN_CELL_ACCURACY * validation["celdas_totales"] and not result["inventadas"],
        }

    summary["duracion_s"] = round(time.perf_counter() - t0)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    with tracked_run(STAGE, f"{EXP}{'-' + ADJUSTMENT if ADJUSTMENT else ''}", {"modelo": e5.MODEL, "juez": settings.llm_model_judge, "ajuste": str(ADJUSTMENT)}):
        log_metrics({"cumple": float(summary["cumple"]), "llamadas_llm": float(summary["llamadas_llm"])})

    return summary


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1, default=str))
