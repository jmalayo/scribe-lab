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

EXP = "seleccion_embeddings_v1"
STAGE = "tables-embeddings"
RESULTS_DIR = REPO_ROOT / "experiments/tables-embeddings/results" / EXP
RECORDS = REPO_ROOT / "corpus_demo/tablas/music-tagger.json"
MIN_TOP3 = 13
CORRECT = {
    "T01": {"music-tagger-benchmark#1"},
    "T02": {"music-tagger-benchmark#2"},
    "T03": {"music-tagger-benchmark#4"},
    "T04": {"music-tagger-benchmark#6"},
    "T05": {"music-tagger-benchmark#8", "fewshot-resultados#2"},
    "T06": {"tagger-music-genesis#1"},
    "T07": {"fewshot-resultados#1"},
    "T08": {"async-music-fetch-engine-README#lista2"},
    "T09": {"async-music-fetch-engine-README#lista1"},
    "T10": {"fewshot-resultados#2"},
    "T11": {"music-tagger-benchmark#5"},
    "T12": {"music-tagger-benchmark#8"},
    "T13": {"music-tagger-benchmark#6"},
    "T14": set(),
}


def main() -> dict:

    summary_path = RESULTS_DIR / "summary.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP para no sobrescribir resultados.")

    spec = importlib.util.spec_from_file_location("corpus_routes", REPO_ROOT / "experiments/corpus-routes/run.py")
    e5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e5)

    records = json.loads(RECORDS.read_text(encoding="utf-8"))
    expected = e5.parse_expected_tables()
    embedder = get_embedder()
    vectors = dict(zip((r["id"] for r in records), embedder.encode([tables.describe(r) for r in records], normalize_embeddings=True), strict=True))
    rows = []

    for table_id, spec_table in expected.items():
        request = spec_table["pedido"]
        ranked = tables.ranked_by_similarity(embedder.encode(request, normalize_embeddings=True), vectors)
        top = [rid for rid, _ in ranked[: tables.TOP_TABLES]]
        has_table = bool(CORRECT[table_id])
        covered = [r["id"] for r in records if tables.covers(r, request)]
        rows.append({
            "tabla": table_id,
            "pedido": request,
            "top3": [{"id": rid, "similitud": round(score, 4)} for rid, score in ranked[: tables.TOP_TABLES]],
            "margen_1_2": round(ranked[0][1] - ranked[1][1], 4),
            "correcta_en_top3": bool(CORRECT[table_id] & set(top)) if has_table else None,
            "correcta_en_top1": bool(CORRECT[table_id] & set(top[:1])) if has_table else None,
            "registros_que_cubren": covered,
            "sin_tabla_detectado": not covered if not has_table else None,
            "entidades": tables.entities(request),
        })

    with_table = [r for r in rows if r["correcta_en_top3"] is not None]
    no_table = [r for r in rows if r["correcta_en_top3"] is None]
    top3 = sum(r["correcta_en_top3"] for r in with_table) + sum(bool(r["sin_tabla_detectado"]) for r in no_table)
    summary = {
        "exp": EXP,
        "embedder": settings.embedding_model,
        "registros": len(records),
        "descripcion": "documento + sección + columnas + primeras 3 filas",
        "regla": f"tabla correcta en el top 3 en ≥ {MIN_TOP3}/14 (en T14, sin tabla detectado por código)",
        "top3": f"{top3}/{len(rows)}",
        "top1": f"{sum(r['correcta_en_top1'] for r in with_table)}/{len(with_table)}",
        "fuera_del_top3": [r["tabla"] for r in with_table if not r["correcta_en_top3"]],
        "sin_tabla_mal": [r["tabla"] for r in no_table if not r["sin_tabla_detectado"]],
        "cumple": top3 >= MIN_TOP3,
        "detenido_en": "medición sin generación" if top3 < MIN_TOP3 else "medición sin generación superada",
        "llamadas_llm": 0,
        "por_pedido": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    with tracked_run(STAGE, EXP, {"embedder": settings.embedding_model, "registros": len(records)}):
        log_metrics({"top3": float(top3), "cumple": float(summary["cumple"]), "llamadas_llm": 0.0})

    return summary


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in main().items() if k != "por_pedido"}, ensure_ascii=False, indent=1))
