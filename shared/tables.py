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
