from __future__ import annotations

import json
import re
from collections.abc import Callable
from textwrap import dedent

from shared.prompts import build_context_text, chunk_block

MAX_ROWS = 8
MAX_COLUMNS = 5
NOT_FOUND = "no encontrado"
NOT_IN_DOCUMENTS = "no está en los documentos"
LIST_WORDS = ("lista", "todas", "todos", "cada", "cuáles")
MISSING_ROWS_NOTE = "Puede faltar alguna fila: solo aparecen las que encontré en los fragmentos recuperados."
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
WORD_RE = re.compile(r"\w+")
MIN_WORD = 3

SCHEMA_PROMPT = dedent("""
    Usando ÚNICAMENTE el contexto de abajo, propone el esquema de la tabla que pide el usuario. No llenes la tabla.

    - "columnas": los encabezados. La primera columna identifica cada fila. Máximo 5.
    - "filas": el valor de la primera columna en cada fila. Máximo 8. Si el pedido nombra las filas, usa esas; si pide una lista, toma las filas del contexto.

    Contexto: {context}
    Pedido: {request}
    """).strip()

ROW_PROMPT = dedent("""
    Llena una fila de la tabla usando ÚNICAMENTE el contexto de abajo.

    Para cada columna devuelve "valor", "fuente" (el nombre del documento) y "cita" (el texto exacto del contexto de donde sale el valor, copiado tal cual). Si el contexto no tiene el valor, pon "valor": "no encontrado" y deja "cita" vacía.

    Pedido: {request}
    Fila: {key} = {row}
    Columnas: {columns}

    Contexto: {context}
    """).strip()

CITATION_RULE = (
    "\n\nSi das un valor, la cita es obligatoria: copia carácter por carácter la fila de la tabla o la oración del "
    "contexto donde aparece ese valor, incluido el nombre de la fila. Si no puedes copiar esa cita, pon \"no encontrado\"."
)

SCHEMA_FORMAT = {
    "type": "object",
    "properties": {
        "columnas": {"type": "array", "items": {"type": "string"}},
        "filas": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["columnas", "filas"],
}


def row_format(columns: list[str]) -> dict:

    return {
        "type": "object",
        "properties": {
            "celdas": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "columna": {"type": "string", "enum": columns},
                        "valor": {"type": "string"},
                        "fuente": {"type": "string"},
                        "cita": {"type": "string"},
                    },
                    "required": ["columna", "valor", "fuente", "cita"],
                },
            }
        },
        "required": ["celdas"],
    }


def normalize(text: str) -> str:

    return " ".join(str(text).split())


def numbers(text: str) -> set[str]:

    return set(NUMBER_RE.findall(str(text)))


def words(text: str) -> set[str]:

    return {w for w in WORD_RE.findall(str(text).lower()) if len(w) >= MIN_WORD and not w.isdigit()}


def parse_json(raw: str) -> dict:

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}

    return data if isinstance(data, dict) else {}


def propose_schema(llm, request: str, chunks: list[dict]) -> tuple[list[str], list[str]]:

    prompt = SCHEMA_PROMPT.format(context=build_context_text(chunks), request=request)
    data = parse_json(llm.chat([{"role": "user", "content": prompt}], json_format=SCHEMA_FORMAT).text)
    columns = [normalize(c) for c in data.get("columnas") or [] if normalize(c)][:MAX_COLUMNS]
    rows = [normalize(r) for r in data.get("filas") or [] if normalize(r)][:MAX_ROWS]

    return columns, rows


def extract_row(llm, request: str, columns: list[str], row: str, chunks: list[dict], strict_citation: bool = False) -> list[dict]:

    values = columns[1:]
    prompt = ROW_PROMPT.format(
        request=request, key=columns[0], row=row, columns=", ".join(values), context=build_context_text(chunks)
    )

    if strict_citation:
        prompt += CITATION_RULE
    data = parse_json(llm.chat([{"role": "user", "content": prompt}], json_format=row_format(values)).text)
    by_column = {}

    for cell in data.get("celdas") or []:
        if isinstance(cell, dict) and cell.get("columna") in values and cell["columna"] not in by_column:
            by_column[cell["columna"]] = {k: normalize(cell.get(k, "")) for k in ("valor", "fuente", "cita")}

    return [
        {"columna": c, **by_column.get(c, {"valor": NOT_FOUND, "fuente": "", "cita": ""})}
        for c in values
    ]


def row_matches(row: str, quote: str) -> bool:

    row_numbers = numbers(row)

    if row_numbers and not row_numbers <= numbers(quote):
        return False

    row_words = words(row)

    if not row_words:
        return bool(row_numbers)

    return len(row_words & words(quote)) * 2 >= len(row_words)


def verify_cell(cell: dict, row: str, chunks: list[dict]) -> dict:

    value, quote = cell["valor"], cell["cita"]

    if value.lower() == NOT_FOUND:
        return {**cell, "estado": "no_encontrado", "motivo": "", "documento": ""}

    if not quote:
        return {**cell, "estado": "rechazada", "motivo": "sin_cita", "documento": ""}

    source = next((c["doc_id"] for c in chunks if normalize(quote) in normalize(chunk_block(c))), None)

    if source is None:
        reason = "cita_no_literal"
    elif not numbers(value) <= numbers(quote):
        reason = "numero_fuera_de_cita"
    elif not numbers(value) and not words(value) <= words(quote):
        reason = "valor_fuera_de_cita"
    elif not row_matches(row, quote):
        reason = "cita_de_otra_fila"
    else:
        reason = ""

    return {**cell, "estado": "rechazada" if reason else "verificada", "motivo": reason, "documento": source or ""}


def shown_value(cell: dict) -> str:

    if cell["estado"] == "verificada":
        return cell["valor"]

    return NOT_FOUND if cell["estado"] == "no_encontrado" else NOT_IN_DOCUMENTS


def escape(text: str) -> str:

    return normalize(text).replace("|", "\\|")


def render(request: str, columns: list[str], rows: list[dict]) -> str:

    lines = [
        "| " + " | ".join(escape(c) for c in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]

    for row in rows:
        lines.append("| " + " | ".join([escape(row["fila"]), *(escape(shown_value(c)) for c in row["celdas"])]) + " |")

    sources = sorted({c["documento"].split("/")[-1] for r in rows for c in r["celdas"] if c["estado"] == "verificada"})
    text = "\n".join(lines)

    if sources:
        text += "\n\nFuentes: " + ", ".join(f"`{s}`" for s in sources) + "."

    if any(word in request.lower() for word in LIST_WORDS):
        text += f"\n\n{MISSING_ROWS_NOTE}"

    return text


def build_table(llm, retrieve: Callable[[str], list[dict]], request: str, strict_citation: bool = False) -> dict:

    columns, row_names = propose_schema(llm, request, retrieve(request))

    if len(columns) < 2 or not row_names:
        return {"columnas": columns, "filas": [], "markdown": NOT_IN_DOCUMENTS}

    rows = []

    for name in row_names:
        chunks = retrieve(f"{request} {name}")
        cells = [verify_cell(c, name, chunks) for c in extract_row(llm, request, columns, name, chunks, strict_citation)]
        rows.append({"fila": name, "fragmentos": [c["chunk_id"] for c in chunks], "celdas": cells})

    return {"columnas": columns, "filas": rows, "markdown": render(request, columns, rows)}


TABLE_SEPARATOR_RE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")
NONE_TABLE = "ninguna"

SELECT_TABLE_PROMPT = dedent("""
    Usando ÚNICAMENTE esta lista de tablas de los documentos, elige la tabla que responde el pedido. No escribas valores. Si ninguna tabla sirve, elige "ninguna".

    Tablas:
    {catalog}

    Pedido: {request}
    """).strip()

SELECT_PARTS_PROMPT = dedent("""
    Usando ÚNICAMENTE estas listas, elige las columnas y las filas de la tabla que pide el usuario. No escribas valores.

    - "columnas": las columnas de la lista que pide el pedido.
    - "filas": las filas de la lista que pide el pedido; si pide todas, elige todas.
    - "filas_ausentes": filas que el pedido nombra y que no están en la lista.
    - "columnas_ausentes": columnas que el pedido nombra y que no están en la lista.

    Tabla: {table}
    Columnas: {columns}
    Filas: {rows}

    Pedido: {request}
    """).strip()

ABSENT_PROMPT = dedent("""
    Ninguna tabla de los documentos responde este pedido. Usando ÚNICAMENTE el texto del pedido, devuelve las filas y las columnas que nombra. No escribas valores.

    Pedido: {request}
    """).strip()


BULLET_ITEM_RE = re.compile(r"^\s*[-*]\s+(?P<key>(?:`[^`]+`[/,\s]*)+)(?P<rest>.*)$")
DETAIL_RE = re.compile(r"^\s*\*?\((?P<detail>[^)]*)\)\*?")
DESCRIPTION_RE = re.compile(r"^\s*[—–]\s*(?P<description>.*)$")
MIN_LIST_ITEMS = 3
LIST_HEADERS = ["clave", "detalle", "descripción"]


def list_item(line: str) -> list[str] | None:

    match = BULLET_ITEM_RE.match(line)

    if not match:
        return None

    key = match.group("key").replace("`", "").strip().rstrip("/,").strip()
    rest = match.group("rest")
    detail = DETAIL_RE.match(rest)
    detail_text = detail.group("detail").strip() if detail else ""
    rest = rest[detail.end():] if detail else rest
    description = DESCRIPTION_RE.match(rest)

    if not detail and not description:
        return None

    return [key, detail_text, description.group("description").strip() if description else ""]


def split_row(line: str) -> list[str]:

    return [c.strip() for c in line.strip().strip("|").split("|")]


def table_records(documents: dict[str, str]) -> list[dict]:

    records = []

    for name in sorted(documents):
        lines = documents[name].splitlines()
        section, count, lists, i = "", 0, 0, 0

        while i < len(lines):
            heading = HEADING_RE.match(lines[i])

            if heading:
                section = heading.group(1).strip()

            if list_item(lines[i]):
                j = i

                while j < len(lines) and list_item(lines[j]):
                    j += 1

                if j - i >= MIN_LIST_ITEMS:
                    lists += 1
                    raw = [lines[k].strip() for k in range(i, j)]
                    records.append({
                        "id": f"{name.removesuffix('.md')}#lista{lists}",
                        "tipo": "lista",
                        "documento": name,
                        "seccion": section,
                        "encabezados": LIST_HEADERS,
                        "filas": [list_item(line) for line in raw],
                        "lineas": raw,
                    })

                i = j
                continue

            if lines[i].strip().startswith("|") and i + 1 < len(lines) and TABLE_SEPARATOR_RE.match(lines[i + 1]):
                j, raw = i + 2, []

                while j < len(lines) and lines[j].strip().startswith("|"):
                    raw.append(lines[j].strip())
                    j += 1

                count += 1
                records.append({
                    "id": f"{name.removesuffix('.md')}#{count}",
                    "tipo": "tabla",
                    "documento": name,
                    "seccion": section,
                    "encabezados": split_row(lines[i]),
                    "filas": [split_row(line) for line in raw],
                    "lineas": raw,
                })
                i = j
                continue

            i += 1

    return records


def catalog(records: list[dict]) -> str:

    return "\n".join(
        f"- {r['id']} | {r['documento']} | sección: {r['seccion']} | columnas: {', '.join(r['encabezados'])} | "
        f"filas: {', '.join(row[0] for row in r['filas'])}"
        for r in records
    )


def string_list(values: list[str] | None = None) -> dict:

    items = {"type": "string", "enum": values} if values else {"type": "string"}

    return {"type": "array", "items": items}


def select_table(llm, records: list[dict], request: str) -> str:

    schema = {"type": "object", "properties": {"tabla": {"type": "string", "enum": [*(r["id"] for r in records), NONE_TABLE]}}, "required": ["tabla"]}
    prompt = SELECT_TABLE_PROMPT.format(catalog=catalog(records), request=request)
    choice = parse_json(llm.chat([{"role": "user", "content": prompt}], json_format=schema).text).get("tabla")

    return choice if choice in {r["id"] for r in records} else NONE_TABLE


def select_parts(llm, record: dict | None, request: str) -> dict:

    if record is None:
        schema = {"type": "object", "properties": {"filas_ausentes": string_list(), "columnas_ausentes": string_list()}, "required": ["filas_ausentes", "columnas_ausentes"]}
        prompt = ABSENT_PROMPT.format(request=request)
    else:
        columns, rows = record["encabezados"][1:], [row[0] for row in record["filas"]]
        schema = {
            "type": "object",
            "properties": {
                "columnas": string_list(columns),
                "filas": string_list(rows),
                "filas_ausentes": string_list(),
                "columnas_ausentes": string_list(),
            },
            "required": ["columnas", "filas", "filas_ausentes", "columnas_ausentes"],
        }
        prompt = SELECT_PARTS_PROMPT.format(table=record["id"], columns=", ".join(columns), rows=", ".join(rows), request=request)

    data = parse_json(llm.chat([{"role": "user", "content": prompt}], json_format=schema).text)

    return {key: [normalize(v) for v in data.get(key) or [] if normalize(v)] for key in ("columnas", "filas", "filas_ausentes", "columnas_ausentes")}


def assemble(record: dict | None, parts: dict, chunks: list[dict]) -> dict:

    key = record["encabezados"][0] if record else ""
    chosen = [c for c in (record["encabezados"][1:] if record else []) if c in parts["columnas"]][:MAX_COLUMNS - 1]
    absent_columns = [c for c in parts["columnas_ausentes"] if c not in chosen][: MAX_COLUMNS - 1 - len(chosen)]
    columns = [key or "Fila", *chosen, *absent_columns]
    rows = []

    for raw, cells in zip(record["lineas"] if record else [], record["filas"] if record else [], strict=True):
        if cells[0] not in parts["filas"] or len(rows) >= MAX_ROWS:
            continue

        values = []

        for column in chosen:
            index = record["encabezados"].index(column)
            cell = {"columna": column, "valor": cells[index] if index < len(cells) else "", "fuente": record["documento"], "cita": raw}
            values.append(verify_cell(cell, cells[0], chunks))

        values += [{"columna": c, "valor": NOT_FOUND, "fuente": "", "cita": "", "estado": "no_encontrado", "motivo": "", "documento": ""} for c in absent_columns]
        rows.append({"fila": cells[0], "celdas": values})

    for name in parts["filas_ausentes"]:
        if len(rows) < MAX_ROWS and name not in {r["fila"] for r in rows}:
            rows.append({"fila": name, "celdas": [
                {"columna": c, "valor": NOT_FOUND, "fuente": "", "cita": "", "estado": "no_encontrado", "motivo": "", "documento": ""}
                for c in columns[1:]
            ]})

    return {"tabla": record["id"] if record else NONE_TABLE, "columnas": columns, "filas": rows}


def catalog_words(record: dict) -> set[str]:

    return words(" ".join([record["seccion"], *record["encabezados"], *(row[0] for row in record["filas"])]))


def shortlist(records: list[dict], request: str, size: int) -> list[dict]:

    asked = words(request)
    ranked = sorted(records, key=lambda r: (-len(asked & catalog_words(r)), r["id"]))

    return ranked[:size]


def build_table_from_records(
    llm, records: list[dict], chunks_by_document: dict[str, list[dict]], request: str, shortlist_size: int | None = None
) -> dict:

    options = shortlist(records, request, shortlist_size) if shortlist_size else records
    table_id = select_table(llm, options, request)
    record = next((r for r in records if r["id"] == table_id), None)
    parts = select_parts(llm, record, request)
    built = assemble(record, parts, chunks_by_document.get(record["documento"], []) if record else [])

    return {**built, "seleccion": parts, "markdown": render(request, built["columnas"], built["filas"])}


def save_table_records(docs, corpus_dir: str) -> dict[str, int]:

    from pathlib import Path

    counts = {}

    for library in sorted({d.library for d in docs}):
        records = table_records({d.doc_id.split("/")[-1]: d.text for d in docs if d.library == library})
        path = Path(corpus_dir) / "tablas" / f"{library}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        counts[library] = len(records)

    return counts


DESCRIPTION_ROWS = 3
TOP_TABLES = 3
REQUEST_STOPWORDS = {
    "tabla", "tablas", "lista", "listar", "compárame", "compara", "comparando", "cada", "una", "uno", "con", "del", "las",
    "los", "por", "que", "qué", "sus", "sin", "para", "tiene", "cuántas", "cuántos", "entre", "como", "valor", "dame",
}
ENTITY_RE = re.compile(r"(?<![\w-])(?:[A-ZÁÉÍÓÚÑ][\w-]*|[a-z]+[A-Z][\w-]*|[a-z0-9]+(?:_[a-z0-9]+)+)(?:\s+(?:[A-ZÁÉÍÓÚÑ][\w-]*|\d[\w.-]*))*")
NO_TABLE_TEXT = "No hay una tabla con «{subject}» en los documentos."
SUBJECT_RE = re.compile(r"^(?:tabla|lista(?: en una tabla)?)\s+(?:del?|de los|de las|de la)?\s*", re.IGNORECASE)


def describe(record: dict) -> str:

    rows = ", ".join(row[0] for row in record["filas"][:DESCRIPTION_ROWS])

    return f"{record['documento']} — {record['seccion']}. Columnas: {', '.join(record['encabezados'])}. Filas: {rows}"


def request_words(request: str) -> set[str]:

    return words(request) - REQUEST_STOPWORDS


def covers(record: dict, request: str) -> bool:

    return bool(request_words(request) & catalog_words(record))


def entities(request: str) -> list[str]:

    found = [m.group(0).strip() for m in ENTITY_RE.finditer(request)]

    return [e for e in found if e.split()[0].lower() not in REQUEST_STOPWORDS]


def missing_entities(request: str, record: dict | None, document_text: str = "") -> list[str]:

    known = catalog_words(record) if record else set()
    text = document_text.lower()

    return [e for e in entities(request) if not words(e) <= known and e.lower() not in text]


def subject(request: str) -> str:

    return SUBJECT_RE.sub("", request.strip()).rstrip(".?")


def ranked_by_similarity(request_vector, record_vectors: dict[str, list[float]]) -> list[tuple[str, float]]:

    import numpy as np

    q = np.asarray(request_vector, dtype=float)
    scores = {
        rid: float(np.dot(q, v) / (np.linalg.norm(q) * np.linalg.norm(v)))
        for rid, v in ((rid, np.asarray(vec, dtype=float)) for rid, vec in record_vectors.items())
    }

    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


NO_DATA_TABLE = "No hay una tabla con esos datos en los documentos."
TABLE_CHOICE_MARGIN = 0.00053
MAX_OPTIONS = 5


def search_text(record: dict) -> str:

    return f"{record['documento']} — {record['seccion']}. Columnas: {', '.join(record['encabezados'])}. Filas: {', '.join(row[0] for row in record['filas'])}"


def hybrid_ranking(request: str, request_vector, records: list[dict], record_vectors: dict[str, list[float]], k: int = 60) -> list[tuple[str, float]]:

    from shared.retrieval import BM25Index

    bm25 = BM25Index([{"chunk_id": r["id"], "text": search_text(r)} for r in records])
    lexical = bm25.search(request, len(records))
    dense = [{"chunk_id": rid} for rid, _ in ranked_by_similarity(request_vector, record_vectors)]
    fused = {}

    for ranking in (lexical, dense):
        for rank, item in enumerate(ranking):
            fused[item["chunk_id"]] = fused.get(item["chunk_id"], 0.0) + 1.0 / (k + rank + 1)

    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


def options_to_show(ranking: list[tuple[str, float]], margin: float) -> list[str]:

    if len(ranking) > 1 and ranking[0][1] - ranking[1][1] < margin:
        return [rid for rid, _ in ranking[:MAX_OPTIONS]]

    return [ranking[0][0]]


def all_rows_missing(request: str, candidates: list[dict]) -> bool:

    asked = entities(request)

    if not asked:
        return False

    known = set().union(*(catalog_words(r) for r in candidates)) if candidates else set()

    return all(not words(e) <= known for e in asked)
