import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared import tables  # noqa: E402
from shared.ingest import get_embedder  # noqa: E402
from shared.settings import settings  # noqa: E402
from shared.tracking import log_metrics, tracked_run  # noqa: E402

EXP = "seleccion_hibrida_v1"
STAGE = "tables-hybrid"
RESULTS_DIR = REPO_ROOT / "experiments/tables-hybrid/results" / EXP
RECORDS = REPO_ROOT / "corpus_demo/tablas/music-tagger.json"
TRAIN_IDS = ("T01", "T03", "T05", "T07", "T09", "T11", "T13")
MIN_SHOWN = 13
EPSILON = 1e-6
PILOT_IDS = ("T01", "T05", "T07", "T13", "T14")
MIN_CELL_ACCURACY = 0.90
ABSENT_TABLES = ("T13", "T14")


def load_module(name: str, path: Path):

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


embeddings_exp = load_module("tables_embeddings", REPO_ROOT / "experiments/tables-embeddings/run.py")
tables_v2 = load_module("tables_v2", REPO_ROOT / "experiments/tables-v2/run.py")
e5 = load_module("corpus_routes", REPO_ROOT / "experiments/corpus-routes/run.py")
CORRECT = embeddings_exp.CORRECT


def calibrate(rankings: dict[str, list[tuple[str, float]]]) -> dict:

    wrong_gaps = [
        rankings[t][0][1] - rankings[t][1][1]
        for t in TRAIN_IDS
        if CORRECT[t] and rankings[t][0][0] not in CORRECT[t]
    ]
    margin = max(wrong_gaps) + EPSILON if wrong_gaps else 0.0

    return {"margen": margin, "pedidos_de_entrenamiento_con_1a_equivocada": len(wrong_gaps)}


def chosen_record(row: dict, by_id: dict) -> dict | None:

    if row["sin_tabla"]:
        return None

    shown = row["opciones_mostradas"]
    correct = [rid for rid in shown if rid in CORRECT[row["tabla"]]]

    return by_id[correct[0] if len(shown) > 1 and correct else shown[0]]


def build(llm, row: dict, by_id: dict, chunks_by_document: dict, documents: dict) -> dict:

    request = row["pedido"]
    record = chosen_record(row, by_id)

    if record is None:
        rows = [{"fila": e, "celdas": [{"columna": "Dato pedido", "valor": tables.NOT_FOUND, "fuente": "", "cita": "", "estado": "no_encontrado", "motivo": "", "documento": ""}]} for e in tables.entities(request)]
        closest = ", ".join(f"`{by_id[r]['documento']}` ({by_id[r]['seccion']})" for r in [o["id"] for o in row["top5"][:3]])
        built = {"tabla": tables.NONE_TABLE, "columnas": ["Fila", "Dato pedido"], "filas": rows}
        return {**built, "seleccion": {}, "markdown": f"{tables.NO_DATA_TABLE} Las más cercanas: {closest}.\n\n" + tables.render(request, built["columnas"], rows)}

    parts = tables.select_parts(llm, record, request)
    parts = parts | {"filas_ausentes": tables.missing_entities(request, record, documents.get(record["documento"], "")), "columnas_ausentes": []}
    built = tables.assemble(record, parts, chunks_by_document.get(record["documento"], []))

    return {**built, "seleccion": parts, "markdown": tables.render(request, built["columnas"], built["filas"])}


def run_llm(rows: list[dict], by_id: dict, expected: dict) -> dict:

    documents = e5.load_documents()
    chunks_by_document = {}

    for c in e5.load_chunks(e5.qdrant()):
        chunks_by_document.setdefault(c["document"], []).append(c)

    records = {r["id"]: r for r in by_id.values()}
    validation = tables_v2.validate(expected, records, chunks_by_document, documents)
    total = validation["celdas_totales"]

    if not (validation["esperadas_como_respuesta"]["celdas_correctas"] == f"{total}/{total}" and validation["respuesta_erronea"]["celdas_correctas"].startswith("0/")):
        return {"detenido_en": "validación del evaluador", "llamadas_llm": 0, "validacion": validation}

    llm = tables_v2.CountingLLM(e5.build_llm("tablas"))
    allowed = total - int(-(-MIN_CELL_ACCURACY * total // 1))
    order = [*PILOT_IDS, *(t for t in expected if t not in PILOT_IDS)]
    by_table = {r["tabla"]: r for r in rows}
    results, built_rows, stop = {}, [], None

    for n, table_id in enumerate(order, 1):
        built = build(llm, by_table[table_id], by_id, chunks_by_document, documents)
        results[table_id] = tables_v2.evaluate(table_id, expected[table_id], built, documents)
        built_rows.append({"tabla_pedida": table_id, "tabla_elegida": built["tabla"], "seleccion": built["seleccion"], "filas": built["filas"], "markdown": built["markdown"]})
        errors = sum(not c["correcta"] for r in results.values() for c in r["celdas"])
        invented = any(r["inventadas"] for r in results.values())
        absent_bad = any(not c["correcta"] for t in ABSENT_TABLES if t in results for c in results[t]["celdas"] if c["esperado"] == tables.NOT_FOUND)
        print(f"{table_id}: {sum(c['correcta'] for c in results[table_id]['celdas'])}/{len(results[table_id]['celdas'])}, errores {errors}, llamadas {llm.calls}", flush=True)

        if n == len(PILOT_IDS) and all(sum(c["correcta"] for c in results[t]["celdas"]) == 0 for t in PILOT_IDS):
            stop = "piloto: 0/5"
            break

        if errors > allowed or invented or absent_bad:
            stop = f"corte: errores {errors} > {allowed} permitidos" if errors > allowed else ("corte: celda inventada" if invented else "corte: «no encontrado» mal en T13/T14")
            break

    absent_rows = {
        b["tabla_pedida"]: [r["fila"] for r in b["filas"] if r["celdas"] and all(c["estado"] == "no_encontrado" for c in r["celdas"])]
        for b in built_rows
        if b["tabla_pedida"] in ABSENT_TABLES
    }
    built_rows = [{k: v for k, v in b.items() if k != "filas"} for b in built_rows]
    (RESULTS_DIR / "tablas_generadas.json").write_text(json.dumps(built_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    cells = [c for r in results.values() for c in r["celdas"]]

    return {
        "llamadas_llm": llm.calls,
        "detenido_en": stop or "corrida completa",
        "tablas_corridas": list(results),
        "validacion": {k: validation[k]["celdas_correctas"] for k in ("esperadas_como_respuesta", "respuesta_erronea")},
        **tables_v2.score(results),
        "celdas_mal": [c for c in cells if not c["correcta"]],
        "filas_ausentes_nombradas": absent_rows,
    }


def main() -> dict:

    summary_path = RESULTS_DIR / "summary.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    records = json.loads(RECORDS.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in records}
    expected = e5.parse_expected_tables()
    embedder = get_embedder()
    vectors = dict(zip((r["id"] for r in records), embedder.encode([tables.search_text(r) for r in records], normalize_embeddings=True), strict=True))
    rankings = {
        t: tables.hybrid_ranking(s["pedido"], embedder.encode(s["pedido"], normalize_embeddings=True), records, vectors)
        for t, s in expected.items()
    }
    calibration = calibrate(rankings)
    rows = []

    for table_id, spec in expected.items():
        shown = tables.options_to_show(rankings[table_id], calibration["margen"])
        no_table = tables.all_rows_missing(spec["pedido"], [by_id[r] for r in shown])
        has_table = bool(CORRECT[table_id])
        ok = (not no_table and bool(CORRECT[table_id] & set(shown))) if has_table else no_table
        rows.append({
            "tabla": table_id,
            "entrenamiento": table_id in TRAIN_IDS,
            "pedido": spec["pedido"],
            "top5": [{"id": rid, "rrf": round(score, 5)} for rid, score in rankings[table_id][:5]],
            "margen_1_2": round(rankings[table_id][0][1] - rankings[table_id][1][1], 6),
            "opciones_mostradas": shown,
            "pregunta_al_usuario": len(shown) > 1,
            "entidades": tables.entities(spec["pedido"]),
            "sin_tabla": no_table,
            "bien": ok,
        })

    passed = sum(r["bien"] for r in rows)
    t14 = next(r for r in rows if r["tabla"] == "T14")
    summary = {
        "exp": EXP,
        "embedder": settings.embedding_model,
        "registros": len(records),
        "regla": f"tabla correcta entre las opciones mostradas en ≥ {MIN_SHOWN}/14 y T14 detectado como «sin tabla»",
        "calibracion": calibration,
        "bien": f"{passed}/{len(rows)}",
        "mal": [r["tabla"] for r in rows if not r["bien"]],
        "t14_sin_tabla": t14["sin_tabla"],
        "preguntas_al_usuario": f"{sum(r['pregunta_al_usuario'] for r in rows)}/{len(rows)}",
        "cumple": passed >= MIN_SHOWN and t14["sin_tabla"],
        "llamadas_llm": 0,
        "por_pedido": rows,
    }
    summary["detenido_en"] = "medición sin generación" if not summary["cumple"] else "medición sin generación superada"

    if summary["cumple"]:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        run = run_llm(rows, by_id, expected)
        correct, total = (int(x) for x in run["celdas_correctas"].split("/")) if "celdas_correctas" in run else (0, 1)
        summary["corrida"] = run
        summary["llamadas_llm"] = run["llamadas_llm"]
        summary["detenido_en"] = run["detenido_en"]
        summary["cumple_final"] = run["detenido_en"] == "corrida completa" and correct >= MIN_CELL_ACCURACY * 86 and not run.get("inventadas")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    with tracked_run(STAGE, EXP, {"embedder": settings.embedding_model, "registros": len(records)}):
        log_metrics({"bien": float(passed), "cumple": float(summary["cumple"]), "llamadas_llm": float(summary["llamadas_llm"]), "margen": calibration["margen"]})

    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps({k: v for k, v in s.items() if k != "por_pedido"}, ensure_ascii=False, indent=1))
    for r in s["por_pedido"]:
        print(r["tabla"], "bien" if r["bien"] else "MAL", r["margen_1_2"], r["opciones_mostradas"][:5], r["entidades"], "sin_tabla" if r["sin_tabla"] else "")
