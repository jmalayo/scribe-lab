from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from textwrap import dedent

GLOSSARY: dict[str, tuple[str, ...]] = {
    "HPSS": ("HPSS", "separación armónico-percusiva"),
    "MERT": ("MERT",),
    "CLAP": ("CLAP",),
    "Random Forest": ("Random Forest",),
    "árbol de decisión": ("árbol de decisión",),
    "silhouette": ("silhouette",),
    "workers": ("worker", "workers"),
    "Spotify": ("Spotify",),
    "yt-dlp": ("yt-dlp",),
    "notube": ("notube",),
    "SQLite": ("SQLite",),
    "librosa": ("librosa",),
    "STFT": ("STFT",),
    "perc_ratio": ("perc_ratio",),
    "Spearman": ("Spearman",),
    "k-shot": ("k-shot",),
    "prototipos": ("prototipo", "prototipos"),
    "Docker": ("Docker",),
    "cookies": ("cookies",),
    "OAuth": ("OAuth",),
    "balanced accuracy": ("balanced accuracy",),
    "kernel": ("kernel", "kernels"),
    "zero-shot": ("zero-shot",),
    "embeddings": ("embedding", "embeddings"),
    "leave-one-out": ("leave-one-out",),
    "FFmpeg": ("FFmpeg",),
    "FastAPI": ("FastAPI",),
    "género": ("género", "géneros"),
    "XGBoost": ("XGBoost",),
    "Whisper": ("Whisper",),
    "Nova Micro": ("Nova Micro",),
    "SVM": ("SVM",),
    "PostgreSQL": ("PostgreSQL",),
    "Redis": ("Redis",),
    "CNN": ("CNN",),
}

DOCUMENT_ALIASES: dict[str, tuple[str, ...]] = {
    "music-tagger-benchmark.md": ("music-tagger-benchmark", "benchmark"),
    "tagger-music-genesis.md": ("tagger-music-genesis", "genesis"),
    "PLAN-fewshot-mert-prototipos.md": ("PLAN-fewshot-mert-prototipos", "plan few-shot", "plan fewshot"),
    "fewshot-resultados.md": ("fewshot-resultados", "resultados few-shot", "resultados del few-shot"),
    "async-music-fetch-engine-README.md": ("async-music-fetch-engine-README", "async-music-fetch-engine", "motor de descarga"),
}

OPERATIONS = ("menciones", "documentos", "documento_top", "tamano", "temas")
TERM_OPERATIONS = {"menciones", "documentos", "documento_top"}
ALL_DOCUMENTS = "todos"
NO_TERM = "ninguno"
TOP_TERMS = 5
MIN_TOKEN_LENGTH = 4
DEFINITION_NOTE = "Conté menciones (apariciones de las palabras), no el espacio que cada documento le dedica."
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
QUOTED_RE = re.compile(r"«[^»]*»|`[^`]*`")
TOKEN_RE = re.compile(r"\w+")

STOPWORDS = {
    "para", "como", "pero", "este", "esta", "esto", "estos", "estas", "entre", "sobre", "desde", "hasta", "donde",
    "cuando", "porque", "sino", "cada", "todo", "todos", "toda", "todas", "otro", "otra", "otros", "otras", "solo",
    "también", "tiene", "tienen", "puede", "pueden", "hace", "hacer", "sin", "con", "más", "menos", "muy", "ese",
    "esa", "eso", "esos", "esas", "aquí", "allí", "ahora", "antes", "después", "mismo", "misma", "según", "sólo",
    "that", "this", "with", "from", "have", "true", "false", "none", "default", "será", "sería", "fueron", "están",
    "está", "sean", "fue", "son", "hay", "una", "uno", "unos", "unas", "del", "las", "los", "que", "por", "the",
    "and", "for", "not", "nunca", "siempre", "ningún", "ninguna", "ninguno", "algún", "alguna", "alguno", "dentro",
    "cual", "cuál", "cuales", "cuáles", "quien", "quién", "tanto", "tanta", "vez", "veces", "lugar", "parte",
}

PARAMS_PROMPT = dedent("""
    Extrae los parámetros de la pregunta usando ÚNICAMENTE estas listas cerradas. No respondas la pregunta.

    Operaciones:
    - menciones: cuántas veces aparece o se menciona un término.
    - documentos: en qué documentos aparece un término.
    - documento_top: qué documento menciona más un término.
    - tamano: cuántos documentos o fragmentos hay.
    - temas: de qué temas o términos principales habla un documento.

    Términos (con sus variantes): {terms}
    Si la pregunta busca un término que no está en la lista, usa "ninguno".

    Documentos: {documents}
    Si la pregunta no nombra un documento, usa "todos".

    Pregunta: {question}
    """).strip()

TOPICS_PROMPT = dedent("""
    Redacta en español una o dos oraciones sobre los términos más distintivos del documento {document}, usando ÚNICAMENTE esta lista. Nombra cada término con su número de menciones tal cual. No agregues otros números ni otros términos.

    Lista: {terms}
    """).strip()


def term_pattern(alias: str) -> re.Pattern:

    return re.compile(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", re.IGNORECASE)


def count_mentions(text: str, aliases: tuple[str, ...]) -> int:

    return sum(len(term_pattern(alias).findall(text)) for alias in aliases)


def quoted(items) -> str:

    return ", ".join(f"«{item}»" for item in items)


def code(name: str) -> str:

    return f"`{name}`"


def distinctive_terms(documents: dict[str, str], top: int = TOP_TERMS) -> dict[str, list[tuple[str, int]]]:

    counts = {
        name: Counter(
            token for token in (t.lower() for t in TOKEN_RE.findall(text))
            if len(token) >= MIN_TOKEN_LENGTH and token not in STOPWORDS and not any(ch.isdigit() for ch in token)
        )
        for name, text in documents.items()
    }
    df = Counter(token for c in counts.values() for token in c)
    n = len(documents)
    result = {}

    for name, c in counts.items():
        scored = sorted(((tf * math.log(n / df[token]), token) for token, tf in c.items() if df[token] < n), key=lambda x: (-x[0], x[1]))
        result[name] = [(token, c[token]) for _, token in scored[:top]]

    return result


@dataclass
class CorpusIndex:
    documents: dict[str, str]
    chunks: list[dict]
    distinctive: dict[str, list[tuple[str, int]]] = field(default_factory=dict)

    @classmethod
    def build(cls, documents: dict[str, str], chunks: list[dict]) -> CorpusIndex:

        return cls(documents=documents, chunks=chunks, distinctive=distinctive_terms(documents))

    @staticmethod
    def chunk_text(chunk: dict) -> str:

        tables = chunk.get("tables") or []

        if isinstance(tables, str):
            tables = json.loads(tables or "[]")

        return " ".join([chunk["text"], *(t.get("text_content", "") for t in tables)])

    def chunks_of(self, document: str | None = None) -> list[dict]:

        return [c for c in self.chunks if document is None or c["document"] == document]


@dataclass
class StatsRequest:
    operacion: str
    termino: str
    documento: str


@dataclass
class StatsAnswer:
    text: str
    numbers: set[str]
    data: dict


def detect_document(question: str, documents: list[str]) -> str:

    found = []

    for name in documents:
        for alias in (name, *DOCUMENT_ALIASES.get(name, ())):
            match = term_pattern(alias).search(question)
            if match:
                found.append((match.start(), -len(alias), name))

    return min(found)[2] if found else ALL_DOCUMENTS


def params_schema(documents: list[str] | None) -> dict:

    properties = {
        "operacion": {"type": "string", "enum": list(OPERATIONS)},
        "termino": {"type": "string", "enum": [*GLOSSARY, NO_TERM]},
    }

    if documents is not None:
        properties["documento"] = {"type": "string", "enum": [*documents, ALL_DOCUMENTS]}

    return {"type": "object", "properties": properties, "required": list(properties)}


def params_prompt(question: str, documents: list[str]) -> str:

    terms = "; ".join(f"{key} ({', '.join(aliases)})" for key, aliases in GLOSSARY.items())

    return PARAMS_PROMPT.format(terms=terms, documents=", ".join(documents), question=question)


def extract_request(llm, question: str, documents: list[str], document_by_code: bool = False) -> StatsRequest:

    schema = params_schema(None if document_by_code else documents)
    raw = llm.chat([{"role": "user", "content": params_prompt(question, documents)}], json_format=schema).text

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {}

    operation = data.get("operacion") if data.get("operacion") in OPERATIONS else "menciones"
    term = data.get("termino") if data.get("termino") in GLOSSARY else NO_TERM
    document = data.get("documento") if data.get("documento") in documents else ALL_DOCUMENTS

    if term != NO_TERM and not count_mentions(question, GLOSSARY[term]):
        term = NO_TERM

    if document_by_code:
        document = detect_document(question, documents)
    elif document != ALL_DOCUMENTS and not term_pattern(document.removesuffix(".md")).search(question):
        document = ALL_DOCUMENTS

    return StatsRequest(operation, term, document)


def mentions_by_document(index: CorpusIndex, aliases: tuple[str, ...]) -> dict[str, int]:

    return {name: count_mentions(text, aliases) for name, text in index.documents.items()}


def chunks_with(index: CorpusIndex, aliases: tuple[str, ...], document: str | None = None) -> int:

    return sum(1 for c in index.chunks_of(document) if count_mentions(CorpusIndex.chunk_text(c), aliases))


def ranking(per_document: dict[str, int]) -> list[tuple[str, int]]:

    return sorted(((name, n) for name, n in per_document.items() if n), key=lambda x: (-x[1], x[0]))


def zero_text(aliases: tuple[str, ...], document: str | None, n_docs: int, n_chunks: int) -> str:

    where = f" en {code(document)}" if document else f". Busqué en los {n_docs} documentos y los {n_chunks} fragmentos"

    return f"0 con estos términos: {quoted(aliases)}{where}."


def unknown_term_text() -> str:

    return f"No tengo ese término en la lista de términos que sé contar. Puedo contar: {', '.join(GLOSSARY)}. ¿Cuál quieres?"


def answer_mentions(index: CorpusIndex, aliases: tuple[str, ...], document: str | None) -> tuple[str, dict]:

    per_document = mentions_by_document(index, aliases)
    n_docs, n_chunks = len(index.documents), len(index.chunks)

    if document:
        total = per_document[document]
        doc_chunks = len(index.chunks_of(document))
        hits = chunks_with(index, aliases, document)
        data = {"menciones": total, "fragmentos": hits, "fragmentos_documento": doc_chunks}

        if not total:
            return zero_text(aliases, document, n_docs, n_chunks), data

        text = (
            f"Busqué {quoted(aliases)} en {code(document)}: {total} menciones, "
            f"en {hits} de sus {doc_chunks} fragmentos. {DEFINITION_NOTE}"
        )

        return text, data

    total = sum(per_document.values())
    ranked = ranking(per_document)
    hits = chunks_with(index, aliases)
    data = {"menciones": total, "documentos": len(ranked), "fragmentos": hits, "por_documento": dict(ranked)}

    if not total:
        return zero_text(aliases, None, n_docs, n_chunks), data

    detail = "; ".join(f"{code(name)}: {n}" for name, n in ranked)
    text = (
        f"Busqué {quoted(aliases)}: {total} menciones en {len(ranked)} de {n_docs} documentos "
        f"y en {hits} de {n_chunks} fragmentos. Por documento: {detail}. {DEFINITION_NOTE}"
    )

    return text, data


def answer_documents(index: CorpusIndex, aliases: tuple[str, ...]) -> tuple[str, dict]:

    ranked = ranking(mentions_by_document(index, aliases))
    n_docs = len(index.documents)
    data = {"documentos": len(ranked), "por_documento": dict(ranked)}

    if not ranked:
        return zero_text(aliases, None, n_docs, len(index.chunks)), data

    detail = ", ".join(f"{code(name)} ({n} menciones)" for name, n in ranked)

    return f"Busqué {quoted(aliases)}: aparece en {len(ranked)} de {n_docs} documentos: {detail}.", data


def answer_top_document(index: CorpusIndex, aliases: tuple[str, ...]) -> tuple[str, dict]:

    ranked = ranking(mentions_by_document(index, aliases))
    total = sum(n for _, n in ranked)
    data = {"menciones": total, "por_documento": dict(ranked)}

    if not ranked:
        return zero_text(aliases, None, len(index.documents), len(index.chunks)), data

    best = [name for name, n in ranked if n == ranked[0][1]]
    rest = [(name, n) for name, n in ranked if name not in best]
    lead = (
        f"el documento que más lo menciona es {code(best[0])}"
        if len(best) == 1
        else f"empatan {', '.join(code(name) for name in best)}"
    )
    text = f"Busqué {quoted(aliases)}: {lead}, con {ranked[0][1]} de {total} menciones."

    if rest:
        text += " Le siguen: " + ", ".join(f"{code(name)} ({n})" for name, n in rest) + "."

    return f"{text} {DEFINITION_NOTE}", data


def answer_size(index: CorpusIndex, document: str | None) -> tuple[str, dict]:

    n_docs, n_chunks = len(index.documents), len(index.chunks)

    if document:
        doc_chunks = len(index.chunks_of(document))
        chars = len(index.documents[document])
        data = {"fragmentos_documento": doc_chunks, "caracteres": chars}

        return f"{code(document)} tiene {doc_chunks} de los {n_chunks} fragmentos del corpus y {chars} caracteres.", data

    per_document = Counter(c["document"] for c in index.chunks)
    detail = "; ".join(f"{code(name)}: {per_document[name]}" for name in sorted(index.documents))
    data = {"documentos": n_docs, "fragmentos": n_chunks, "por_documento": dict(per_document)}

    return f"El corpus tiene {n_docs} documentos y {n_chunks} fragmentos. Fragmentos por documento: {detail}.", data


def topics_template(document: str, terms: list[tuple[str, int]]) -> str:

    detail = ", ".join(f"«{term}» ({n} menciones)" for term, n in terms)

    return (
        f"Términos más distintivos de {code(document)}, calculados al indexar por su frecuencia en ese documento "
        f"frente a los demás: {detail}."
    )


def answer_topics(index: CorpusIndex, document: str | None, llm=None) -> tuple[str, dict]:

    documents = [document] if document else sorted(index.documents)
    data = {"terminos": {name: index.distinctive[name] for name in documents}, "redaccion_llm": None}

    if document and llm is not None:
        terms = index.distinctive[document]
        listing = ", ".join(f"{term}: {n}" for term, n in terms)
        draft = llm.chat([{"role": "user", "content": TOPICS_PROMPT.format(document=document, terms=listing)}]).text
        allowed = {str(n) for _, n in terms}
        ok = not unsupported_numbers(draft, allowed) and all(term.lower() in draft.lower() for term, _ in terms)
        data["redaccion_llm"] = {"texto": draft, "aceptada": ok}

        if ok:
            return draft, data

    return " ".join(topics_template(name, index.distinctive[name]) for name in documents), data


def answer(index: CorpusIndex, request: StatsRequest, llm=None) -> StatsAnswer:

    document = None if request.documento == ALL_DOCUMENTS else request.documento

    if request.operacion in TERM_OPERATIONS and request.termino not in GLOSSARY:
        text, data = unknown_term_text(), {}

    elif request.operacion == "menciones":
        text, data = answer_mentions(index, GLOSSARY[request.termino], document)

    elif request.operacion == "documentos":
        text, data = answer_documents(index, GLOSSARY[request.termino])

    elif request.operacion == "documento_top":
        text, data = answer_top_document(index, GLOSSARY[request.termino])

    elif request.operacion == "tamano":
        text, data = answer_size(index, document)

    else:
        text, data = answer_topics(index, document, llm)

    return StatsAnswer(text=text, numbers=script_numbers(data, len(index.documents), len(index.chunks)), data=data)


def script_numbers(data, n_docs: int, n_chunks: int) -> set[str]:

    found = {str(n_docs), str(n_chunks)}

    def walk(value):

        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            found.add(str(value))
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v)

    walk({k: v for k, v in data.items() if k != "redaccion_llm"})

    return found


def numbers_in(text: str) -> list[str]:

    return NUMBER_RE.findall(QUOTED_RE.sub(" ", text))


def unsupported_numbers(text: str, allowed: set[str]) -> list[str]:

    return [n for n in numbers_in(text) if n not in allowed]
