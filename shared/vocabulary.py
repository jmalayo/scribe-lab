import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from shared.corpus_stats import STOPWORDS

CODE_RE = re.compile(r"`([^`\n]{2,40})`")
IDENTIFIER_RE = re.compile(r"[\w.\-]+")
ACRONYM_RE = re.compile(r"(?<![\w`])([A-Z][A-Z0-9]{1,7})(?![\w`])")
PROPER_RE = re.compile(r"(?<!\w)([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:[ \t]+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)+)(?!\w)")
WORD_RE = re.compile(r"(?<![\w`./-])([a-záéíóúñ][a-záéíóúñ-]{6,})(?![\w`./-])")
ALNUM_RE = re.compile(r"[^\W_]", re.UNICODE)

SHORT_STOPWORDS = {
    "el", "la", "lo", "los", "las", "un", "una", "en", "de", "del", "al", "a", "y", "o", "u", "e", "se", "si", "no",
    "es", "ya", "su", "sus", "mi", "tu", "con", "sin", "por", "the", "an", "of", "in", "on", "to", "is", "it",
}
WEAK_ACRONYMS = {"OK", "ID", "NO", "SI", "EN", "OR", "AND", "THE"}
GENERIC_WORDS = {
    "documento", "ejemplo", "muestra", "completa", "completo", "recurso", "vigente", "archivo", "carpeta", "version",
    "valores", "numero", "proceso", "primero", "primera", "segundo", "segunda", "tercera", "ultimo", "ultima",
    "general", "importante", "procesar", "calcular", "ejecutar", "obtener", "utilizar", "permitir", "siguiente", "anterior", "posible", "necesario", "distinto", "distinta", "mientras",
    "ningun", "cualquier", "nuestro", "nuestra", "porque", "aunque", "ademas", "entonces", "durante", "mediante",
}
GENERIC_SUFFIXES = (
    "cion", "sion", "dad", "mente", "ado", "ada", "ido", "ida", "ento", "encia", "ancia", "oso",
    "osa", "ivo", "iva", "ico", "ica", "ble", "dor", "dora", "ista", "ante", "ente",
)
MAX_DOCUMENT_SHARE = 0.3
MIN_CHUNKS_FOR_SHARE = 20
RARE_MAX_SHARE = 0.05
RARE_MIN_COUNT = 3
STRONG_WEIGHT = 2.0
MIN_CHUNK_ALNUM = 40


def normalize(text: str) -> str:

    decomposed = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))

    return re.sub(r"\s+", " ", stripped).strip()


def _stem(word: str) -> str:

    if len(word) > 5 and word.endswith("es"):
        return word[:-2]

    if len(word) > 4 and word.endswith("s"):
        return word[:-1]

    return word


def term_key(term: str) -> str:

    return " ".join(_stem(w) for w in re.split(r"[\s_-]+", normalize(term)) if w)


def term_pattern(key: str) -> re.Pattern:

    words = [re.escape(w) + r"(?:es|s)?" for w in key.split()]

    return re.compile(r"(?<![\w])" + r"[\s_-]+".join(words) + r"(?![\w])")


def alnum_length(text: str) -> int:

    return len(ALNUM_RE.findall(text or ""))


def chunk_text(chunk: dict) -> str:

    tables = chunk.get("tables") or []

    if isinstance(tables, str):
        return chunk.get("text", "")

    return " ".join([chunk.get("text", ""), *(t.get("text_content", "") for t in tables)])


def _generic(word: str) -> bool:

    key = term_key(word)

    return key in GENERIC_WORDS or key.endswith(GENERIC_SUFFIXES)


def _stopword(value: str) -> bool:

    return normalize(value) in {normalize(w) for w in SHORT_STOPWORDS | STOPWORDS}


def _proper(match: str) -> str | None:

    words = match.split()

    while words and words[0].lower() in SHORT_STOPWORDS | STOPWORDS:
        words = words[1:]

    return " ".join(words) if len(words) >= 2 else None


def candidates(text: str) -> list[tuple[str, bool]]:

    found = []

    for raw in CODE_RE.findall(text):
        value = raw.strip()

        if (
            IDENTIFIER_RE.fullmatch(value)
            and not value.replace(".", "").isdigit()
            and not value.lower().endswith(".md")
            and not (value.isalpha() and value.islower() and _generic(value))
            and alnum_length(value) >= 2
        ):
            found.append((value, True))

    for value in ACRONYM_RE.findall(text):
        if value not in WEAK_ACRONYMS and not value.isdigit() and not _stopword(value):
            found.append((value, True))

    for raw in PROPER_RE.findall(text):
        value = _proper(raw)

        if value:
            found.append((value, True))

    for value in WORD_RE.findall(text):
        if value not in STOPWORDS and "-" not in value.strip("-") and not _generic(value):
            found.append((value, False))
        elif "-" in value.strip("-"):
            found.append((value, True))

    return [(value, strong) for value, strong in found if not _stopword(value)]


@dataclass
class Term:
    termino: str
    clave: str
    documentos: list[str]
    chunks: int
    apariciones: int
    puntaje: float
    pattern: re.Pattern = field(repr=False, compare=False)


@dataclass
class Vocabulary:
    terms: dict[str, Term]

    @classmethod
    def build(cls, chunks: list[dict]) -> "Vocabulary":

        n = len(chunks)
        surface: dict[str, Counter] = {}
        strong: dict[str, bool] = {}
        total: Counter = Counter()
        df: Counter = Counter()
        documents: dict[str, set[str]] = {}

        for chunk in chunks:
            seen = set()

            for value, is_strong in candidates(chunk_text(chunk)):
                key = term_key(value)

                if not key:
                    continue

                surface.setdefault(key, Counter())[value] += 1
                strong[key] = strong.get(key, False) or is_strong
                total[key] += 1
                seen.add(key)
                documents.setdefault(key, set()).add(chunk.get("doc_id", ""))

            df.update(seen)

        terms = {}

        for key, count in total.items():
            share = df[key] / n if n else 1.0

            large = n >= MIN_CHUNKS_FOR_SHARE

            if large and share > MAX_DOCUMENT_SHARE:
                continue

            if not strong[key] and (df[key] < 2 or (large and share > RARE_MAX_SHARE) or count < RARE_MIN_COUNT):
                continue

            weight = STRONG_WEIGHT if strong[key] else 1.0
            terms[key] = Term(
                termino=surface[key].most_common(1)[0][0],
                clave=key,
                documentos=sorted(documents[key]),
                chunks=df[key],
                apariciones=count,
                puntaje=round(weight * count * math.log(1 + n / df[key]), 4),
                pattern=term_pattern(key),
            )

        return cls(terms)

    def mentioned(self, text: str) -> set[str]:

        normalized = normalize(text or "")

        if not normalized:
            return set()

        return {key for key, term in self.terms.items() if term.pattern.search(normalized)}

    def characteristic(self, limit: int) -> list[Term]:

        return sorted(self.terms.values(), key=lambda t: (-t.puntaje, t.clave))[:limit]


def distinct_questions(rows: list[dict]) -> dict[str, dict]:

    questions: dict[str, dict] = {}

    for row in rows:
        key = normalize(row["pregunta"])

        if key:
            entry = questions.setdefault(key, {"texts": set(), "chunks": set()})
            entry["texts"].update(t for t in (row["pregunta"], row.get("pregunta_reescrita")) if t)

            if row.get("chunk_id"):
                entry["chunks"].add(row["chunk_id"])

    return questions


def mentions(vocabulary: Vocabulary, rows: list[dict]) -> Counter:

    counts: Counter = Counter()

    for entry in distinct_questions(rows).values():
        found = set()

        for text in entry["texts"]:
            found |= vocabulary.mentioned(text)

        counts.update(found)

    return counts


def retrieval_counts(vocabulary: Vocabulary, rows: list[dict], chunk_texts: dict[str, str]) -> Counter:

    counts: Counter = Counter()

    for entry in distinct_questions(rows).values():
        if not any(vocabulary.mentioned(text) for text in entry["texts"]):
            continue

        counts.update(c for c in entry["chunks"] if alnum_length(chunk_texts.get(c, "")) >= MIN_CHUNK_ALNUM)

    return counts
