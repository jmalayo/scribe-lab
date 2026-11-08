import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from shared.summaries import DOCUMENT_NAME_RE, REVIEWED_DIR, reviewed_summary
from shared.vocabulary import (
    Term,
    Vocabulary,
    chunk_text,
    mentions,
    normalize,
    retrieval_counts,
    term_key,
    term_pattern,
)

GENERAL_SUMMARY = "general"
GENERAL_TITLE = "Resumen general"
DESCRIPTION_CHARS = 140
PREVIEW_CHARS = 2200
SUMMARY_POINTS = 3
TOP_DOCUMENT_TERMS = 3
HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
MARKUP_RE = re.compile(r"[*_`>#\[\]]")


def doc_name(doc_id: str) -> str:

    return doc_id.rsplit("/", 1)[-1]


def plain(text: str) -> str:

    return re.sub(r"\s+", " ", MARKUP_RE.sub("", text)).strip()


def first_paragraph(markdown: str) -> str:

    body = re.sub(r"^---\n.*?\n---\n", "", markdown, flags=re.DOTALL)

    for block in re.split(r"\n\s*\n", body):
        lines = [line for line in block.strip().splitlines() if line.strip()]

        if lines and not lines[0].lstrip().startswith(("#", "|", "```", "-", "*", ">")):
            return plain(" ".join(lines))

    return ""


def first_point(markdown: str) -> str:

    for line in markdown.splitlines():
        if line.lstrip().startswith(("- ", "* ")):
            return plain(line.lstrip()[2:])

    return ""


def preview(markdown: str, limit: int = PREVIEW_CHARS) -> str:

    text = re.sub(r"^\s*---\s*\n", "", markdown or "").strip()

    if len(text) <= limit:
        return text

    cut = text.rfind("\n\n", 0, limit)

    return text[: cut if cut > limit // 2 else limit].strip()


def points(markdown: str, limit: int = SUMMARY_POINTS) -> list[str]:

    found = [plain(line.lstrip()[2:]) for line in markdown.splitlines() if line.lstrip().startswith(("- ", "* "))]

    return (found or [shorten(first_paragraph(markdown))])[:limit]


def shorten(text: str, limit: int = DESCRIPTION_CHARS) -> str:

    if len(text) <= limit:
        return text

    cut = text[:limit].rsplit(" ", 1)[0]

    return f"{cut}…"


def tables_of(chunk: dict) -> list[str]:

    tables = chunk.get("tables") or []

    if isinstance(tables, str):
        return []

    return [t["text_content"] for t in tables if t.get("text_content")]


def fragments_of(chunks: list[dict], counts: Counter) -> list[dict]:

    return [
        {
            "chunk_id": c["chunk_id"],
            "n": int(c.get("chunk_index") or 0) + 1,
            "texto": c.get("text", ""),
            "tablas": tables_of(c),
            "recuperaciones": counts.get(c["chunk_id"], 0),
        }
        for c in sorted(chunks, key=lambda c: int(c.get("chunk_index") or 0))
    ]


def extra_summaries(summaries_dir: str, name: str) -> list[dict]:

    folder = Path(summaries_dir) / REVIEWED_DIR / name.removesuffix(".md")

    if not DOCUMENT_NAME_RE.match(name) or not folder.is_dir():
        return []

    found = []

    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        heading = HEADING_RE.match(text)
        title = heading.group(1).strip() if heading else path.stem.replace("-", " ").capitalize()
        body = text[heading.end():].strip() if heading else text
        found.append({"id": path.stem, "titulo": title, "markdown": body, "propio": False})

    return found


@dataclass
class Catalog:
    chunks: list[dict]
    corpus_dir: str
    summaries_dir: str
    vocabulary: Vocabulary = field(init=False)
    by_document: dict[str, list[dict]] = field(init=False)
    by_id: dict[str, dict] = field(init=False)
    texts: dict[str, str] = field(init=False)
    normalized: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:

        self.vocabulary = Vocabulary.build(self.chunks)
        self.by_document = {}

        for chunk in self.chunks:
            self.by_document.setdefault(chunk["doc_id"], []).append(chunk)

        for items in self.by_document.values():
            items.sort(key=lambda c: int(c.get("chunk_index") or 0))

        self.texts = {c["chunk_id"]: chunk_text(c) for c in self.chunks}
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.normalized = {
            doc_id: normalize(" ".join(self.texts[c["chunk_id"]] for c in items)) for doc_id, items in self.by_document.items()
        }

    def find(self, name: str) -> str | None:

        return next((doc_id for doc_id in self.by_document if doc_name(doc_id) == name), None)

    def markdown(self, doc_id: str) -> str | None:

        root = Path(self.corpus_dir).resolve()
        path = (root / doc_id).resolve()

        if root not in path.parents or not path.is_file():
            return None

        return path.read_text(encoding="utf-8")

    def counts(self, rows: list[dict], extra: list[dict] = ()) -> Counter:

        if not extra:
            return retrieval_counts(self.vocabulary, rows, self.texts)

        vocabulary = Vocabulary(self.vocabulary.terms | Vocabulary.build(list(extra)).terms)
        texts = self.texts | {c["chunk_id"]: chunk_text(c) for c in extra}

        return retrieval_counts(vocabulary, rows, texts)

    def fragments(self, doc_id: str, counts: Counter) -> list[dict]:

        return fragments_of(self.by_document.get(doc_id, []), counts)

    def own_document(self, row: dict, chunks: list[dict], counts: Counter) -> dict:

        ordered = sorted(chunks, key=lambda c: int(c.get("chunk_index") or 0))
        retrieved = [counts.get(c["chunk_id"], 0) for c in ordered]
        vocabulary = Vocabulary.build(ordered) if ordered else Vocabulary({})

        return {
            "id": row["doc_id"],
            "nombre": row["nombre"],
            "descripcion": shorten(first_paragraph(row["markdown"])),
            "palabras": row["palabras"],
            "fragmentos": len(ordered),
            "fragmentos_usados": sum(1 for n in retrieved if n),
            "recuperaciones": sum(retrieved),
            "temas": [t.termino for t in vocabulary.characteristic(TOP_DOCUMENT_TERMS)],
            "propio": True,
            "vista_previa": preview(row["markdown"]),
        }

    def summaries(self, doc_id: str) -> list[dict]:

        name = doc_name(doc_id)
        general = reviewed_summary(self.summaries_dir, name)
        found = [{"id": GENERAL_SUMMARY, "titulo": GENERAL_TITLE, "markdown": general, "propio": False}] if general else []

        return found + extra_summaries(self.summaries_dir, name)

    def document_terms(self, doc_id: str, limit: int = TOP_DOCUMENT_TERMS) -> list[str]:

        text = self.normalized.get(doc_id, "")
        scored = Counter()

        for term in self.vocabulary.terms.values():
            if doc_id in term.documentos:
                scored[term.termino] = term.puntaje * len(term.pattern.findall(text))

        return [t for t, n in scored.most_common(limit) if n > 0]

    def document(self, doc_id: str, counts: Counter) -> dict:

        markdown = self.markdown(doc_id) or ""
        chunks = self.by_document.get(doc_id, [])
        retrieved = [counts.get(c["chunk_id"], 0) for c in chunks]
        summaries = self.summaries(doc_id)
        description = first_point(summaries[0]["markdown"]) if summaries else ""

        return {
            "id": doc_id,
            "nombre": doc_name(doc_id),
            "descripcion": shorten(description or first_paragraph(markdown)),
            "palabras": len(markdown.split()),
            "fragmentos": len(chunks),
            "fragmentos_usados": sum(1 for n in retrieved if n),
            "recuperaciones": sum(retrieved),
            "temas": self.document_terms(doc_id),
            "propio": False,
            "vista_previa": preview(markdown),
        }

    def documents(self, counts: Counter) -> list[dict]:

        items = [self.document(doc_id, counts) for doc_id in self.by_document]

        return sorted(items, key=lambda d: (-d["recuperaciones"], d["nombre"]))

    def topics(self, rows: list[dict], vocabulary: list[dict], limit: int, extra: list[dict] = ()) -> list[dict]:

        hidden = {v["clave"] for v in vocabulary if v["accion"] == "oculto"}
        added = [v for v in vocabulary if v["accion"] == "agregado"]
        counted = mentions(self.vocabulary, rows)
        own_texts = {}

        for chunk in extra:
            own_texts[chunk["doc_id"]] = f"{own_texts.get(chunk['doc_id'], '')} {normalize(chunk_text(chunk))}"

        result = [self._own_topic(v, rows, own_texts) for v in added]
        taken = {t["clave"] for t in result} | hidden

        for key, n in counted.most_common():
            if len(result) >= max(limit, len(added)):
                break

            if key not in taken:
                result.append(self._topic(self.vocabulary.terms[key], n, "busquedas"))
                taken.add(key)

        for term in self.vocabulary.characteristic(len(self.vocabulary.terms)):
            if len(result) >= max(limit, len(added)):
                break

            if term.clave not in taken:
                result.append(self._topic(term, 0, "corpus"))
                taken.add(term.clave)

        return result

    def _topic(self, term, n: int, origin: str, concept: str | None = None) -> dict:

        return {
            "termino": term.termino,
            "clave": term.clave,
            "menciones": n,
            "documentos": term.documentos,
            "origen": origin,
            "concepto": concept,
        }

    def _own_topic(self, entry: dict, rows: list[dict], own_texts: dict[str, str]) -> dict:

        key = entry["clave"]
        term = self.vocabulary.terms.get(key) or self.own_term(entry["termino"])
        documents = sorted({*term.documentos, *(doc_id for doc_id, text in own_texts.items() if term.pattern.search(text))})

        return self._topic(term, mentions(Vocabulary({key: term}), rows)[key], "propio", entry.get("concepto")) | {
            "termino": entry["termino"],
            "documentos": documents,
        }

    def own_term(self, termino: str) -> Term:

        key = term_key(termino)
        pattern = term_pattern(key)
        documents = sorted(doc_id for doc_id, text in self.normalized.items() if pattern.search(text))

        return Term(termino=termino, clave=key, documentos=documents, chunks=0, apariciones=0, puntaje=0.0, pattern=pattern)
