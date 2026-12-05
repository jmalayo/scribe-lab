import importlib.util
import json
import re
import subprocess
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import FieldCondition, Filter, MatchValue  # noqa: E402

from shared import corpus_stats, summaries, tables  # noqa: E402
from shared.ingest import load_corpus  # noqa: E402
from shared.llm import OllamaClient  # noqa: E402
from shared.retrieval import BM25Index, fetch_all_chunks  # noqa: E402
from shared.settings import settings  # noqa: E402
from shared.tracking import log_metrics, tracked_run  # noqa: E402

EXP = "rutas_corpus_v1"
STAGE = "corpus-routes"
PART = "estadisticas_documento_por_codigo"
ADJUSTMENT = None
TOPICS_DRAFT = False
RESULTS_DIR = REPO_ROOT / "experiments/corpus-routes/results" / EXP
CORPUS_DIR = REPO_ROOT / "corpus_demo/music-tagger"
STATS_SET = REPO_ROOT / "shared/eval/stats/preguntas_estadistica.csv"
CHECKLIST = REPO_ROOT / "shared/eval/summaries/puntos_clave_resumenes.md"
EXPECTED_TABLES = REPO_ROOT / "shared/eval/tables/tablas_esperadas.md"
COLLECTION = "exp_paired_293_73"
MODEL = "llama3.2:3b"
SEED = 42
RUNS = 2
QDRANT_TIMEOUT_S = 120
RETRIES = 3
SUMMARY_TRAIN_DOCS = ("tagger-music-genesis.md", "async-music-fetch-engine-README.md")
TABLE_TRAIN_IDS = ("T01", "T03", "T05", "T07", "T09", "T11", "T13")
ABSENT_TABLES = ("T13", "T14")
MIN_COVERAGE = 0.70
MIN_CELL_ACCURACY = 0.90
EVIDENCE_CHUNKS = 6
LLM_SETTINGS = {
    "estadisticas": {"num_ctx": 4096, "num_predict": 200},
    "resumenes": {"num_ctx": 16384, "num_predict": 900},
    "tablas": {"num_ctx": 8192, "num_predict": 700},
}
JUDGE_OPTIONS = {"temperature": 0.0, "num_ctx": 8192, "num_predict": 300, "seed": SEED}

COVERAGE_PROMPT = """Decide si el resumen cubre la idea del punto. Cuenta como cubierta si la idea está, aunque use otras palabras; no cuenta si solo nombra el tema sin la idea.

Punto: {point}

Resumen:
{summary}"""

SUPPORT_PROMPT = """Decide si los fragmentos del documento respaldan la afirmación. "respaldada": los fragmentos dicen lo mismo. "no_respaldada": la afirmación agrega algo que los fragmentos no dicen o lo contradice.

Documento: {document}

Fragmentos:
{evidence}

Afirmación: {claim}"""

COVERAGE_SCHEMA = {"type": "object", "properties": {"cubierto": {"type": "boolean"}}, "required": ["cubierto"]}
SUPPORT_SCHEMA = {
    "type": "object",
    "properties": {"veredicto": {"type": "string", "enum": ["respaldada", "no_respaldada"]}},
    "required": ["veredicto"],
}


def output(name: str) -> Path:

    suffix = f"_{ADJUSTMENT}" if ADJUSTMENT else ""

    return RESULTS_DIR / f"{name}{suffix}.csv"


def with_retries(fn, *args):

    for attempt in range(1, RETRIES + 1):
        try:
            return fn(*args)
        except Exception as exc:
            if attempt == RETRIES:
                raise
            print(f"reintento {attempt} por {type(exc).__name__}", flush=True)
            time.sleep(10 * attempt)


def build_llm(part: str) -> OllamaClient:

    llm = OllamaClient(settings.llm_host, MODEL, timeout=600, **LLM_SETTINGS[part])
    llm.options["seed"] = SEED

    return llm


def judge(prompt: str, schema: dict) -> dict:

    resp = requests.post(
        f"{settings.llm_host}/api/generate",
        timeout=600,
        json={
            "model": settings.llm_model_judge,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": schema,
            "options": JUDGE_OPTIONS,
        },
    )
    resp.raise_for_status()

    try:
        return json.loads(resp.json().get("response", ""))
    except json.JSONDecodeError:
        return {}


def qdrant() -> QdrantClient:

    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=QDRANT_TIMEOUT_S)


def load_documents() -> dict[str, str]:

    return {d.doc_id.split("/")[-1]: d.text for d in load_corpus(str(CORPUS_DIR.parent)) if d.library == CORPUS_DIR.name}


def load_chunks(client: QdrantClient) -> list[dict]:

    return [
        {**p, "document": p["doc_id"].split("/")[-1], "tables": json.loads(p["tables"]) if isinstance(p.get("tables"), str) else p.get("tables") or []}
        for p in fetch_all_chunks(client, COLLECTION)
    ]


def build_retriever():

    spec = importlib.util.spec_from_file_location("system_questions", REPO_ROOT / "experiments/system-questions/run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pipeline = module.build_pipeline("v1")

    return lambda query: with_retries(lambda q: pipeline.retrieve(q).chunks, query)


def grep_count(alias: str, document: str) -> int:

    out = subprocess.run(["grep", "-o", "-i", "-w", "-F", alias, str(CORPUS_DIR / document)], capture_output=True, text=True, check=False)

    return out.stdout.count("\n")


def stats_truth(row: dict, documents: list[str], client: QdrantClient) -> dict:

    if row["operacion"] == "tamano":
        def count(doc):
            flt = Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=f"{CORPUS_DIR.name}/{doc}"))])
            return client.count(COLLECTION, count_filter=flt, exact=True).count

        if row["documento"] == corpus_stats.ALL_DOCUMENTS:
            return {"documentos": len(documents), "fragmentos": client.count(COLLECTION, exact=True).count}

        return {"fragmentos_documento": count(row["documento"])}

    if row["operacion"] == "temas":
        return {"terminos": {}}

    if row["termino"] not in corpus_stats.GLOSSARY:
        return {}

    aliases = corpus_stats.GLOSSARY[row["termino"]]
    scope = documents if row["documento"] == corpus_stats.ALL_DOCUMENTS else [row["documento"]]
    per_document = {doc: sum(grep_count(a, doc) for a in aliases) for doc in scope}

    return {"menciones": sum(per_document.values()), "por_documento": {d: n for d, n in per_document.items() if n}}


def compare_truth(script: dict, truth: dict, row: dict, index: corpus_stats.CorpusIndex) -> list[str]:

    errors = []

    if row["operacion"] == "temas":
        doc = row["documento"]
        for term, n in index.distinctive[doc]:
            if grep_count(term, doc) != n:
                errors.append(f"tema {term}: script {n}, grep {grep_count(term, doc)}")
        return errors

    for key, value in truth.items():
        if key in script and script[key] != value:
            errors.append(f"{key}: script {script[key]}, verdad {value}")

    return errors


def run_stats() -> dict:

    client = qdrant()
    documents = load_documents()
    index = corpus_stats.CorpusIndex.build(documents, load_chunks(client))
    names = sorted(documents)
    questions = pd.read_csv(STATS_SET, dtype=str).to_dict("records")
    llm = build_llm("estadisticas")
    truth_rows = []

    for q in questions:
        gold = corpus_stats.StatsRequest(q["operacion"], q["termino"], q["documento"])
        script = corpus_stats.answer(index, gold).data
        errors = compare_truth(script, stats_truth(q, names, client), q, index)
        truth_rows.append({"id": q["id"], "errores_script_vs_verdad": errors})

    rows = []

    for run in range(1, RUNS + 1):
        for q in questions:
            request = with_retries(corpus_stats.extract_request, llm, q["pregunta"], names)
            result = corpus_stats.answer(index, request, llm if TOPICS_DRAFT else None)
            unsupported = corpus_stats.unsupported_numbers(result.text, result.numbers)
            zero = request.operacion in corpus_stats.TERM_OPERATIONS and request.termino in corpus_stats.GLOSSARY and result.data.get("menciones", sum(result.data.get("por_documento", {}).values())) == 0
            zero_ok = not zero or f"0 con estos términos: {corpus_stats.quoted(corpus_stats.GLOSSARY[request.termino])}" in result.text
            draft = result.data.get("redaccion_llm")
            rows.append({
                "corrida": run,
                "id": q["id"],
                "pregunta": q["pregunta"],
                "operacion_esperada": q["operacion"],
                "termino_esperado": q["termino"],
                "documento_esperado": q["documento"],
                "operacion": request.operacion,
                "termino": request.termino,
                "documento": request.documento,
                "parametros_correctos": request.operacion == q["operacion"] and request.documento == q["documento"] and (q["operacion"] not in corpus_stats.TERM_OPERATIONS or request.termino == q["termino"]),
                "texto": result.text,
                "numeros_texto": len(corpus_stats.numbers_in(result.text)),
                "numeros_sin_respaldo": " ".join(unsupported),
                "cero_resultados": zero,
                "cero_bien": zero_ok,
                "redaccion_llm": draft["texto"] if draft else "",
                "redaccion_aceptada": draft["aceptada"] if draft else "",
            })

    frame = pd.DataFrame(rows)
    frame.to_csv(output("estadisticas_respuestas"), sep=";", index=False)
    by_run = {}

    for run, part in frame.groupby("corrida"):
        numbers_total = int(part["numeros_texto"].sum())
        unsupported_rows = part[part["numeros_sin_respaldo"] != ""]
        zero_rows = part[part["cero_resultados"]]
        by_run[str(run)] = {
            "numeros_en_texto": numbers_total,
            "numeros_sin_respaldo": int(unsupported_rows["numeros_sin_respaldo"].str.split().str.len().sum()) if len(unsupported_rows) else 0,
            "respuestas_con_numeros_sin_respaldo": sorted(unsupported_rows["id"]),
            "cero_resultados": f"{int(zero_rows['cero_bien'].sum())}/{len(zero_rows)}",
            "cero_mal": sorted(zero_rows[~zero_rows["cero_bien"]]["id"]),
            "parametros_correctos": f"{int(part['parametros_correctos'].sum())}/{len(part)}",
            "parametros_mal": part[~part["parametros_correctos"]][["id", "operacion", "termino", "documento"]].to_dict("records"),
            "redacciones_llm": f"{int((part['redaccion_aceptada'] == True).sum())}/{int((part['redaccion_llm'] != '').sum())} aceptadas",  # noqa: E712
        }

    script_errors = [r for r in truth_rows if r["errores_script_vs_verdad"]]
    meets = all(r["numeros_sin_respaldo"] == 0 and not r["cero_mal"] for r in by_run.values())

    return {
        "n_preguntas": len(questions),
        "script_contra_verdad": {"preguntas_con_diferencias": len(script_errors), "detalle": script_errors},
        "por_corrida": by_run,
        "regla": "100 % de los números del texto final salen del script y toda respuesta con 0 resultados dice «0 con estos términos: [lista]»",
        "cumple": meets and not script_errors,
    }


def parse_checklist() -> dict[str, list[str]]:

    points, current = {}, None

    for line in CHECKLIST.read_text(encoding="utf-8").splitlines():
        header = re.match(r"^## `(.+\.md)`", line)
        if header:
            current = header.group(1)
            points[current] = []
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if current and len(cells) == 3 and cells[0].isdigit():
            points[current].append(cells[1])

    return points


def evidence_for(claim: str, bm25: BM25Index) -> str:

    return "\n\n".join(f"- {c['text']}" + "".join(f"\n{t['text_content']}" for t in c.get("tables") or []) for c in bm25.search(claim, EVIDENCE_CHUNKS))


def run_summaries() -> dict:

    client = qdrant()
    documents = load_documents()
    chunks = load_chunks(client)
    checklist = parse_checklist()
    llm = build_llm("resumenes")
    rows, claim_rows, cache = [], [], {}

    for run in range(1, RUNS + 1):
        for name in sorted(documents):
            generate = summaries.generate_summary_by_section if ADJUSTMENT == "por_seccion" else summaries.generate_summary
            text = with_retries(generate, llm, name, documents[name])
            rows.append({"corrida": run, "documento": name, "resumen": text})

    frame = pd.DataFrame(rows)
    frame.to_csv(output("resumenes"), sep=";", index=False)
    point_rows = []

    for r in frame.itertuples():
        for i, point in enumerate(checklist[r.documento], 1):
            key = ("punto", point, r.resumen)
            if key not in cache:
                cache[key] = bool(judge(COVERAGE_PROMPT.format(point=point, summary=r.resumen), COVERAGE_SCHEMA).get("cubierto"))
            point_rows.append({"corrida": r.corrida, "documento": r.documento, "punto": i, "texto_punto": point, "cubierto_juez": cache[key]})

        bm25 = BM25Index([c for c in chunks if c["document"] == r.documento])
        for j, claim in enumerate(summaries.claims(r.resumen), 1):
            missing = [n for n in corpus_stats.NUMBER_RE.findall(claim) if n not in documents[r.documento]]
            key = ("afirmacion", r.documento, claim)
            if key not in cache:
                cache[key] = judge(SUPPORT_PROMPT.format(document=r.documento, evidence=evidence_for(claim, bm25), claim=claim), SUPPORT_SCHEMA).get("veredicto")
            claim_rows.append({
                "corrida": r.corrida, "documento": r.documento, "afirmacion": j, "texto": claim,
                "numeros_fuera_del_documento": " ".join(missing), "veredicto_juez": cache[key],
            })

    points = pd.DataFrame(point_rows)
    claims_frame = pd.DataFrame(claim_rows)
    points.to_csv(output("resumenes_puntos"), sep=";", index=False)
    claims_frame.to_csv(output("resumenes_afirmaciones"), sep=";", index=False)
    by_run = {}

    for run in range(1, RUNS + 1):
        p = points[points["corrida"] == run]
        c = claims_frame[claims_frame["corrida"] == run]
        flagged = c[(c["veredicto_juez"] != "respaldada") | (c["numeros_fuera_del_documento"] != "")]
        by_run[str(run)] = {
            "cobertura_por_documento": {d: f"{int(g['cubierto_juez'].sum())}/{len(g)}" for d, g in p.groupby("documento")},
            "puntos_no_cubiertos": {d: [int(i) for i in g[~g["cubierto_juez"]]["punto"]] for d, g in p.groupby("documento")},
            "cobertura_total": f"{int(p['cubierto_juez'].sum())}/{len(p)}",
            "afirmaciones": len(c),
            "afirmaciones_marcadas": len(flagged),
            "marcadas": flagged[["documento", "afirmacion", "texto", "numeros_fuera_del_documento", "veredicto_juez"]].to_dict("records"),
        }

    coverage_ok = all(
        int(g["cubierto_juez"].sum()) / len(g) >= MIN_COVERAGE
        for _, g in points.groupby(["corrida", "documento"])
    )

    return {
        "documentos_entrenamiento": list(SUMMARY_TRAIN_DOCS),
        "por_corrida": by_run,
        "regla": "cobertura ≥ 70 % de los puntos clave en cada documento y 0 afirmaciones que no estén en el documento, en las dos corridas",
        "cobertura_cumple_segun_juez": coverage_ok,
        "afirmaciones_por_revisar_a_mano": sum(r["afirmaciones_marcadas"] for r in by_run.values()),
    }


def parse_expected_tables() -> dict[str, dict]:

    expected, current = {}, None

    for line in EXPECTED_TABLES.read_text(encoding="utf-8").splitlines():
        header = re.match(r"^## (T\d+)\. (.+)$", line)
        if header:
            current = header.group(1)
            expected[current] = {"pedido": header.group(2).strip(), "columnas": [], "filas": []}
            continue
        if current and line.startswith("|"):
            cells = [re.sub(r"\s*\(#\d+\)", "", c.strip().replace("**", "")) for c in line.strip().strip("|").split("|")]
            if all(set(c) <= {"-", " "} for c in cells):
                continue
            if not expected[current]["columnas"]:
                expected[current]["columnas"] = cells
            else:
                expected[current]["filas"].append(cells)

    return expected


def similarity(a: str, b: str) -> float:

    wa, wb = tables.words(a), tables.words(b)
    overlap = len(wa & wb) / max(len(wa | wb), 1)

    return max(overlap, SequenceMatcher(None, a.lower(), b.lower()).ratio())


def row_label_matches(expected: str, generated: str) -> bool:

    if tables.numbers(expected):
        return tables.numbers(expected) == tables.numbers(generated) and (not tables.words(expected) or similarity(expected, generated) >= 0.3)

    return similarity(expected, generated) >= 0.6 or tables.words(expected) <= tables.words(generated)


def greedy_match(left: list[str], right: list[str], score) -> dict[int, int]:

    pairs = sorted(((score(a, b), i, j) for i, a in enumerate(left) for j, b in enumerate(right)), reverse=True)
    matched, used = {}, set()

    for s, i, j in pairs:
        if s > 0 and i not in matched and j not in used:
            matched[i] = j
            used.add(j)

    return matched


def cell_correct(expected: str, shown: str) -> bool:

    if expected == tables.NOT_FOUND:
        return shown == tables.NOT_FOUND

    if tables.numbers(expected):
        return tables.numbers(expected) <= tables.numbers(shown)

    words = tables.words(expected)

    return bool(words) and len(words & tables.words(shown)) * 2 >= len(words)


def invented(cell: dict, documents: dict[str, str]) -> bool:

    if cell["estado"] != "verificada":
        return False

    text = documents.get(cell["documento"].split("/")[-1], "")

    if tables.numbers(cell["valor"]):
        return not tables.numbers(cell["valor"]) <= set(corpus_stats.NUMBER_RE.findall(text))

    return not tables.words(cell["valor"]) <= tables.words(text)


def evaluate_table(table_id: str, spec: dict, built: dict, documents: dict[str, str]) -> dict:

    exp_cols = spec["columnas"][1:]
    gen_cols = built["columnas"][1:] if built["columnas"] else []
    col_map = greedy_match(exp_cols, gen_cols, lambda a, b: similarity(a, b))
    gen_rows = built["filas"]
    row_map = greedy_match(
        [r[0] for r in spec["filas"]],
        [r["fila"] for r in gen_rows],
        lambda a, b: similarity(a, b) + 1 if row_label_matches(a, b) else 0,
    )
    cells = []

    for i, exp_row in enumerate(spec["filas"]):
        for k, exp_value in enumerate(exp_row[1:]):
            expected_value = tables.NOT_FOUND if exp_value.lower() == tables.NOT_FOUND else exp_value
            gen_row = gen_rows[row_map[i]] if i in row_map else None
            gen_cell = gen_row["celdas"][col_map[k]] if gen_row is not None and k in col_map else None
            shown = tables.shown_value(gen_cell) if gen_cell else ""
            cells.append({
                "tabla": table_id,
                "fila_esperada": exp_row[0],
                "columna_esperada": exp_cols[k],
                "esperado": expected_value,
                "fila_generada": gen_row["fila"] if gen_row else "",
                "columna_generada": gen_cols[col_map[k]] if k in col_map else "",
                "mostrado": shown,
                "estado": gen_cell["estado"] if gen_cell else "sin_celda",
                "motivo": gen_cell["motivo"] if gen_cell else ("fila_faltante" if gen_row is None else "columna_faltante"),
                "cita": gen_cell["cita"] if gen_cell else "",
                "correcta": cell_correct(expected_value, shown) if gen_cell else False,
            })

    all_generated = [c for r in gen_rows for c in r["celdas"]]
    extra_rows = [r["fila"] for j, r in enumerate(gen_rows) if j not in row_map.values()]

    return {
        "celdas": cells,
        "celdas_inventadas": [c["valor"] for c in all_generated if invented(c, documents)],
        "filas_faltantes": [spec["filas"][i][0] for i in range(len(spec["filas"])) if i not in row_map],
        "filas_extra": extra_rows,
    }


def run_tables() -> dict:

    documents = load_documents()
    expected = parse_expected_tables()
    retrieve = build_retriever()
    llm = build_llm("tablas")
    built_rows, cell_rows, per_table = [], [], {}

    for run in range(1, RUNS + 1):
        for table_id, spec in expected.items():
            built = tables.build_table(llm, retrieve, spec["pedido"], ADJUSTMENT == "cita_obligatoria")
            result = evaluate_table(table_id, spec, built, documents)
            built_rows.append({"corrida": run, "tabla": table_id, "pedido": spec["pedido"], "columnas": json.dumps(built["columnas"], ensure_ascii=False), "markdown": built["markdown"], "filas": json.dumps(built["filas"], ensure_ascii=False)})
            cell_rows += [{"corrida": run, **c} for c in result["celdas"]]
            per_table[f"{run}:{table_id}"] = {k: v for k, v in result.items() if k != "celdas"}
            print(f"corrida {run} {table_id}: {sum(c['correcta'] for c in result['celdas'])}/{len(result['celdas'])}", flush=True)

    pd.DataFrame(built_rows).to_csv(output("tablas_generadas"), sep=";", index=False)
    cells = pd.DataFrame(cell_rows)
    cells.to_csv(output("tablas_celdas"), sep=";", index=False)
    by_run = {}

    for run in range(1, RUNS + 1):
        c = cells[cells["corrida"] == run]
        absent = c[c["tabla"].isin(ABSENT_TABLES) & (c["esperado"] == tables.NOT_FOUND)]
        invented_cells = {t: v["celdas_inventadas"] for k, v in per_table.items() if k.startswith(f"{run}:") and v["celdas_inventadas"] for t in [k.split(":")[1]]}
        by_run[str(run)] = {
            "celdas_correctas": f"{int(c['correcta'].sum())}/{len(c)}",
            "exactitud": round(float(c["correcta"].mean()), 4),
            "por_tabla": {t: f"{int(g['correcta'].sum())}/{len(g)}" for t, g in c.groupby("tabla")},
            "entrenamiento": f"{int(c[c['tabla'].isin(TABLE_TRAIN_IDS)]['correcta'].sum())}/{int(c['tabla'].isin(TABLE_TRAIN_IDS).sum())}",
            "prueba": f"{int(c[~c['tabla'].isin(TABLE_TRAIN_IDS)]['correcta'].sum())}/{int((~c['tabla'].isin(TABLE_TRAIN_IDS)).sum())}",
            "celdas_inventadas": invented_cells,
            "no_encontrado_en_T13_T14": f"{int(absent['correcta'].sum())}/{len(absent)}",
            "no_encontrado_mal": absent[~absent["correcta"]][["tabla", "fila_esperada", "mostrado"]].to_dict("records"),
            "motivos_de_error": c[~c["correcta"]]["motivo"].value_counts().to_dict(),
            "filas_faltantes": {k.split(":")[1]: v["filas_faltantes"] for k, v in per_table.items() if k.startswith(f"{run}:") and v["filas_faltantes"]},
            "filas_extra": {k.split(":")[1]: v["filas_extra"] for k, v in per_table.items() if k.startswith(f"{run}:") and v["filas_extra"]},
        }

    meets = all(
        r["exactitud"] >= MIN_CELL_ACCURACY and not r["celdas_inventadas"] and r["no_encontrado_en_T13_T14"].split("/")[0] == r["no_encontrado_en_T13_T14"].split("/")[1]
        for r in by_run.values()
    )

    return {
        "tablas_entrenamiento": list(TABLE_TRAIN_IDS),
        "por_corrida": by_run,
        "regla": "≥ 90 % de celdas correctas con valor y cita verificados por código, 0 celdas inventadas y «no encontrado» en las celdas ausentes de T13 y T14, en las dos corridas",
        "cumple": meets,
    }


STATS_PILOT = ("ST01", "ST25", "ST32", "ST41", "ST45")
WRONG_NUMBER = " Además, 987654 menciones."


class CountingLLM:

    def __init__(self, llm):
        self.llm = llm
        self.calls = 0

    def chat(self, messages, json_format=False):
        self.calls += 1
        return self.llm.chat(messages, json_format)


def run_stats_by_code() -> dict:

    client = qdrant()
    documents = load_documents()
    index = corpus_stats.CorpusIndex.build(documents, load_chunks(client))
    names = sorted(documents)
    questions = pd.read_csv(STATS_SET, dtype=str).to_dict("records")
    gold = [corpus_stats.answer(index, corpus_stats.StatsRequest(q["operacion"], q["termino"], q["documento"])) for q in questions]
    validation = {
        "documento_por_codigo": f"{sum(corpus_stats.detect_document(q['pregunta'], names) == q['documento'] for q in questions)}/{len(questions)}",
        "esperadas_sin_numeros_sin_respaldo": f"{sum(not corpus_stats.unsupported_numbers(a.text, a.numbers) for a in gold)}/{len(gold)}",
        "erroneas_detectadas": f"{sum(bool(corpus_stats.unsupported_numbers(a.text + WRONG_NUMBER, a.numbers)) for a in gold)}/{len(gold)}",
    }
    valid = all(v.split("/")[0] == v.split("/")[1] for v in validation.values())
    summary = {"n_preguntas": len(questions), "validacion_sin_llm": validation, "evaluador_valido": valid}

    if not valid:
        return summary | {"detenido_en": "validación del evaluador", "llamadas_llm": 0, "cumple": False}

    llm = CountingLLM(build_llm("estadisticas"))
    order = [*(q for q in questions if q["id"] in STATS_PILOT), *(q for q in questions if q["id"] not in STATS_PILOT)]
    rows, stop = [], None

    for n, q in enumerate(order, 1):
        request = with_retries(corpus_stats.extract_request, llm, q["pregunta"], names, True)
        result = corpus_stats.answer(index, request)
        unsupported = corpus_stats.unsupported_numbers(result.text, result.numbers)
        rows.append({
            "id": q["id"], "pregunta": q["pregunta"], "operacion_esperada": q["operacion"], "termino_esperado": q["termino"],
            "documento_esperado": q["documento"], "operacion": request.operacion, "termino": request.termino,
            "documento": request.documento, "documento_correcto": request.documento == q["documento"],
            "parametros_correctos": request.operacion == q["operacion"] and request.documento == q["documento"] and (q["operacion"] not in corpus_stats.TERM_OPERATIONS or request.termino == q["termino"]),
            "texto": result.text, "numeros_texto": len(corpus_stats.numbers_in(result.text)), "numeros_sin_respaldo": " ".join(unsupported),
        })

        if n == len(STATS_PILOT) and not any(r["parametros_correctos"] for r in rows):
            stop = "piloto: 0/5 con parámetros correctos"
            break

        if unsupported or request.documento != q["documento"]:
            stop = f"corte en {q['id']}: " + ("número sin respaldo" if unsupported else "documento incorrecto")
            break

    frame = pd.DataFrame(rows)
    frame.to_csv(output("estadisticas_documento_por_codigo_respuestas"), sep=";", index=False)

    return summary | {
        "llamadas_llm": llm.calls,
        "detenido_en": stop or "corrida completa",
        "preguntas_corridas": len(frame),
        "numeros_en_texto": int(frame["numeros_texto"].sum()),
        "numeros_sin_respaldo": int((frame["numeros_sin_respaldo"] != "").sum()),
        "documento_correcto": f"{int(frame['documento_correcto'].sum())}/{len(frame)}",
        "parametros_correctos": f"{int(frame['parametros_correctos'].sum())}/{len(frame)}",
        "parametros_mal": frame[~frame["parametros_correctos"]][["id", "operacion", "termino", "documento"]].to_dict("records"),
        "regla": "0 números sin respaldo y documento correcto en 53/53",
        "cumple": stop is None and len(frame) == len(questions) and bool(frame["documento_correcto"].all()) and not (frame["numeros_sin_respaldo"] != "").any(),
    }


PARTS = {"estadisticas": run_stats, "resumenes": run_summaries, "tablas": run_tables, "estadisticas_documento_por_codigo": run_stats_by_code}


def main() -> dict:

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{ADJUSTMENT}" if ADJUSTMENT else ""
    summary_path = RESULTS_DIR / f"summary_{PART}{suffix}.json"

    if summary_path.exists():
        raise SystemExit(f"{summary_path} ya existe; cambiar EXP o ADJUSTMENT para no sobrescribir resultados.")

    t0 = time.perf_counter()
    result = PARTS[PART]()
    summary = {
        "exp": EXP,
        "parte": PART,
        "ajuste": ADJUSTMENT,
        "modelo": MODEL,
        "juez": settings.llm_model_judge,
        "semilla": SEED,
        "corridas": 1 if PART == "estadisticas_documento_por_codigo" else RUNS,
        "duracion_s": round(time.perf_counter() - t0),
        **result,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    with tracked_run(STAGE, f"{EXP}-{PART}{suffix}", {"modelo": MODEL, "parte": PART, "ajuste": str(ADJUSTMENT), "juez": settings.llm_model_judge}):
        log_metrics({"cumple": float(bool(summary.get("cumple", summary.get("cobertura_cumple_segun_juez"))))})
        if "llamadas_llm" in summary:
            log_metrics({"llamadas_llm": float(summary["llamadas_llm"])})

    return summary


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1, default=str))
