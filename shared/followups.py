from __future__ import annotations

import json
import re
from pathlib import Path

from shared import tables
from shared.router import normalize

SHORTCUTS: dict[str, tuple[str, ...]] = {
    "fuente": (
        "mostrar fuente literal",
        "muestra la fuente",
        "muéstrame la fuente",
        "mostrar la fuente",
        "ver la fuente",
        "ver fuente",
        "fuente literal",
        "muéstrame la tabla tal cual",
    ),
    "tabla": (
        "ver como tabla",
        "ponlo en una tabla",
        "ponlo en tabla",
        "muéstralo como tabla",
        "en una tabla",
    ),
    "estado": (
        "dónde nos quedamos",
        "en dónde nos quedamos",
        "en qué nos quedamos",
        "de qué estábamos hablando",
        "qué te pregunté antes",
        "resume la conversación",
    ),
}
NORMALIZED = {normalize(phrase): name for name, phrases in SHORTCUTS.items() for phrase in phrases}
STATE_TURNS = 5
ROUTE_PREFIX = "atajo_"
STATE_ANSWER_CHARS = 300
TABLE_MARKER_RE = re.compile(r"\[\[TABLE:\d+\]\]")
NO_PREVIOUS = "No hay una respuesta anterior en este chat."
NEEDS_SESSION = "Este atajo necesita un chat guardado."
NO_SOURCES = "La respuesta anterior no usó fragmentos de los documentos."
NO_TABLE = "Las fuentes de la respuesta anterior no incluyen una tabla de los documentos."
NO_TURNS = "Todavía no hay preguntas en este chat."


def match_shortcut(text: str) -> str | None:

    return NORMALIZED.get(normalize(text))


def citation_chunks(citations: list[dict]) -> list[dict]:

    return [
        {
            "chunk_id": c["chunk_id"],
            "doc_id": c["doc_id"],
            "text": TABLE_MARKER_RE.sub("", c.get("texto") or "").strip(),
            "tables": [{"text_content": t} for t in c.get("tablas") or []],
        }
        for c in citations
    ]


def sources_markdown(citations: list[dict]) -> tuple[str, bool]:

    if not citations:
        return NO_SOURCES, False

    blocks = []

    for i, chunk in enumerate(citation_chunks(citations), 1):
        parts = [f"**{i}. `{chunk['doc_id'].split('/')[-1]}`**", chunk["text"], *(t["text_content"] for t in chunk["tables"])]
        blocks.append("\n\n".join(p for p in parts if p))

    return "Fragmentos que usó la respuesta anterior, tal como están en los documentos:\n\n" + "\n\n---\n\n".join(blocks), True


def load_records(corpus_dir: str) -> list[dict]:

    folder = Path(corpus_dir) / "tablas"

    if not folder.is_dir():
        return []

    return [r for path in sorted(folder.glob("*.json")) for r in json.loads(path.read_text(encoding="utf-8"))]


def records_in_sources(records: list[dict], chunks: list[dict]) -> list[dict]:

    blocks = [tables.normalize(tables.chunk_block(c)) for c in chunks]

    return [r for r in records if any(tables.normalize(line) in block for block in blocks for line in r["lineas"])]


def rank_candidates(candidates: list[dict], question: str, embedder) -> list[str]:

    if len(candidates) < 2 or embedder is None or not question:
        return [r["id"] for r in candidates[:1]]

    vectors = dict(zip((r["id"] for r in candidates), embedder.encode([tables.search_text(r) for r in candidates], normalize_embeddings=True), strict=True))
    ranking = tables.hybrid_ranking(question, embedder.encode(question, normalize_embeddings=True), candidates, vectors)

    return tables.options_to_show(ranking, tables.TABLE_CHOICE_MARGIN)


def table_markdown(citations: list[dict], records: list[dict], question: str = "", embedder=None) -> tuple[str, bool]:

    chunks = citation_chunks(citations)
    candidates = records_in_sources(records, chunks)

    if not candidates:
        return NO_TABLE, False

    by_id = {r["id"]: r for r in candidates}
    shown = rank_candidates(candidates, question, embedder)

    if len(shown) > 1:
        options = "\n".join(f"{i}. `{by_id[rid]['documento']}`, sección «{by_id[rid]['seccion']}»: {', '.join(by_id[rid]['encabezados'][:4])}" for i, rid in enumerate(shown, 1))
        return f"Las fuentes tienen varias tablas parecidas a la pregunta; ¿cuál quieres ver?\n\n{options}", True

    record = by_id[shown[0]]
    parts = {"columnas": record["encabezados"][1:], "filas": [row[0] for row in record["filas"]], "filas_ausentes": [], "columnas_ausentes": []}
    built = tables.assemble(record, parts, chunks)
    text = tables.render("", built["columnas"], built["filas"])
    shown_columns, shown_rows = len(built["columnas"]), len(built["filas"])
    title = f"Tabla de `{record['documento']}`, sección «{record['seccion']}»:"

    if shown_columns < len(record["encabezados"]) or shown_rows < len(record["filas"]):
        text += f"\n\nSe muestran {shown_columns} de {len(record['encabezados'])} columnas y {shown_rows} de {len(record['filas'])} filas."

    return f"{title}\n\n{text}", True


def state_markdown(turns: list[dict], limit: int = STATE_TURNS) -> tuple[str, bool]:

    answered = [t for t in turns if t.get("respuesta")]

    if not answered:
        return NO_TURNS, False

    lines = ["Lo último de esta conversación:"]

    for i, turn in enumerate(answered[-limit:], 1):
        answer = " ".join(turn["respuesta"].split())

        if len(answer) > STATE_ANSWER_CHARS:
            answer = answer[: STATE_ANSWER_CHARS - 1].rstrip() + "…"

        lines.append(f"{i}. **Pregunta:** {turn['pregunta']}\n   **Respuesta:** {answer}")

    return "\n\n".join(lines), True


def answer(name: str, turns: list[dict], records: list[dict], embedder=None) -> tuple[str, bool]:

    if name == "estado":
        return state_markdown(turns)

    previous = next((t for t in reversed(turns) if t.get("respuesta") and not (t.get("ruta") or "").startswith(ROUTE_PREFIX)), None)

    if previous is None:
        return NO_PREVIOUS, False

    if name == "fuente":
        return sources_markdown(previous.get("citas") or [])

    return table_markdown(previous.get("citas") or [], records, previous.get("pregunta", ""), embedder)


SUMMARY_REQUEST_RE = re.compile(
    r"^(?:(?:dame|hazme|muestrame|quiero) )?(?:(?:un|el) )?(?:resumen (?:de|del)|resume|resumeme|de que trata|"
    r"(?:cuales son )?los puntos (?:importantes|principales|clave) (?:de|del)) (?P<rest>.+)$"
)
SUMMARY_FILLERS = {"el", "la", "los", "documento", "archivo", "md", "de", "del"}


def summary_request(question: str, documents: list[str]) -> str | None:

    from shared.corpus_stats import ALL_DOCUMENTS, DOCUMENT_ALIASES, detect_document

    match = SUMMARY_REQUEST_RE.match(normalize(question))

    if not match:
        return None

    document = detect_document(question, documents)

    if document == ALL_DOCUMENTS:
        return None

    left = match.group("rest")

    for alias in sorted((document.removesuffix(".md"), *DOCUMENT_ALIASES.get(document, ())), key=len, reverse=True):
        left = re.sub(rf"\b{re.escape(normalize(alias))}\b", " ", left)

    return document if set(left.split()) <= SUMMARY_FILLERS else None


COUNT_REQUEST_RE = re.compile(
    r"^cuantas veces (?:aparece|se menciona|sale|se nombra) (?:el termino |la palabra )?(?P<term>.+?)"
    r"(?: en (?:los documentos|el corpus|(?P<doc>.+)))?$"
)


def count_request(question: str, documents: list[str]):

    from shared.corpus_stats import (
        ALL_DOCUMENTS,
        GLOSSARY,
        StatsRequest,
        detect_document,
    )

    match = COUNT_REQUEST_RE.match(normalize(question))

    if not match:
        return None

    term = next((key for key, aliases in GLOSSARY.items() if match.group("term") in {normalize(a) for a in aliases}), None)

    if term is None:
        return None

    document = ALL_DOCUMENTS

    if match.group("doc"):
        document = detect_document(question, documents)

        if document == ALL_DOCUMENTS:
            return None

    return StatsRequest("menciones", term, document)
