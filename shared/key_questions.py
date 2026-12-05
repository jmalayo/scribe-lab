import json
import re
from collections import Counter
from dataclasses import dataclass, field

from shared.vocabulary import Vocabulary, alnum_length, distinct_questions

SEED_MIN = 4
WINDOW = 10
MAX_GROUP = 4
MAX_DOCUMENTS = 3
NEIGHBOR_DISTANCE = 2
CO_RETRIEVAL_MIN = 2
SIMILARITY_MIN = 0.75
DUPLICATE_SIMILARITY = 0.9
SEED_TOP = 5
GROUP_TOP = 10
MAX_GENERATIONS = 10
MAX_QUESTION_WORDS = 30
MIN_CHUNK_ALNUM = 40

SPANISH_WORDS = {
    "que", "de", "la", "el", "en", "los", "las", "por", "para", "con", "como", "cual", "cuales", "cuanto", "cuanta",
    "cuantos", "cuantas", "se", "un", "una", "del", "al", "y", "es", "son", "su", "sus", "lo", "entre", "segun",
    "donde", "cuando", "quien", "porque", "sobre", "hay", "fue", "tiene", "obtuvo", "dio", "usa", "sin",
}
ENGLISH_WORDS = {"the", "what", "how", "is", "are", "of", "and", "to", "in", "does", "which", "why", "with", "for", "was"}

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"pregunta": {"type": "string"}},
    "required": ["pregunta"],
}

SYSTEM_PROMPT = (
    "Propones preguntas para explorar documentos. Escribe siempre en español neutro. "
    "Responde solo con JSON."
)

USER_PROMPT = """Estos fragmentos son de los documentos del usuario:

{fragments}

Escribe UNA pregunta que se pueda responder solo con estos fragmentos.
- En español neutro, aunque algún fragmento esté en inglés.
- Conserva los términos técnicos tal como aparecen (por ejemplo `{example}`).
- Una sola pregunta, de hasta {words} palabras, sin responderla.
- Que una persona la entienda sin haber leído los fragmentos.

Devuelve {{"pregunta": "..."}}."""


@dataclass
class Stored:
    id: str
    semilla_chunk_id: str
    estado: str
    recuperaciones: int
    chunks: list[str]
    texto: str | None = None
    posicion: int | None = None


@dataclass
class Plan:
    window: list[tuple[str, int, Stored | None]] = field(default_factory=list)
    pending: list[tuple[str, int]] = field(default_factory=list)

    @property
    def seeds(self) -> list[str]:

        return [seed for seed, _, _ in self.window]


def normalize_words(text: str) -> list[str]:

    from shared.vocabulary import normalize

    return re.findall(r"[a-zñ]+", normalize(text))


def is_spanish(text: str) -> bool:

    words = normalize_words(text)
    spanish = sum(1 for w in words if w in SPANISH_WORDS)
    english = sum(1 for w in words if w in ENGLISH_WORDS)

    return spanish >= 2 and spanish > english


def clean_question(text: str) -> str:

    question = re.sub(r"\s+", " ", (text or "").strip().strip('"').strip())

    if question and not question.endswith("?"):
        question = f"{question}?"

    if question and not question.startswith("¿"):
        question = f"¿{question}"

    return question


def parse_question(raw: str) -> str:

    try:
        value = json.loads(raw).get("pregunta", "")
    except (json.JSONDecodeError, AttributeError):
        match = re.search(r'"pregunta"\s*:\s*"([^"]+)"', raw or "")
        value = match.group(1) if match else ""

    return clean_question(value)


def ranked_seeds(counts: Counter, corpus_ids: set[str], active: set[str]) -> list[tuple[str, int]]:

    found = [(cid, n) for cid, n in counts.items() if n >= SEED_MIN and cid in corpus_ids]

    return sorted(found, key=lambda item: (-item[1], item[0] not in active, item[0]))


def co_retrieval(vocabulary: Vocabulary, rows: list[dict]) -> dict[str, Counter]:

    together: dict[str, Counter] = {}

    for entry in distinct_questions(rows).values():
        if not any(vocabulary.mentioned(text) for text in entry["texts"]):
            continue

        for chunk in entry["chunks"]:
            together.setdefault(chunk, Counter()).update(other for other in entry["chunks"] if other != chunk)

    return together


def build_group(
    seed: dict,
    by_document: dict[str, list[dict]],
    by_id: dict[str, dict],
    together: Counter,
    similar: dict[str, float],
    texts: dict[str, str],
) -> list[dict]:

    index = int(seed.get("chunk_index") or 0)
    neighbors = {
        c["chunk_id"]
        for c in by_document.get(seed["doc_id"], [])
        if c["chunk_id"] != seed["chunk_id"] and abs(int(c.get("chunk_index") or 0) - index) <= NEIGHBOR_DISTANCE
    }
    eligible = {cid for cid, n in together.items() if n >= CO_RETRIEVAL_MIN} | neighbors | {
        cid for cid, score in similar.items() if score >= SIMILARITY_MIN
    }
    eligible.discard(seed["chunk_id"])
    ordered = sorted(
        (cid for cid in eligible if cid in by_id and alnum_length(texts.get(cid, "")) >= MIN_CHUNK_ALNUM),
        key=lambda cid: (-together.get(cid, 0), -similar.get(cid, 0.0), cid not in neighbors, cid),
    )
    group = [seed]
    documents = {seed["doc_id"]}

    for cid in ordered:
        if len(group) >= MAX_GROUP:
            break

        chunk = by_id[cid]

        if chunk["doc_id"] not in documents and len(documents) >= MAX_DOCUMENTS:
            continue

        group.append(chunk)
        documents.add(chunk["doc_id"])

    return group


def plan_window(ranked: list[tuple[str, int]], stored: dict[str, Stored], existing: set[str], window: int = WINDOW) -> Plan:

    plan = Plan()
    covered: set[str] = set()

    for seed, n in ranked:
        if len(plan.window) + len(plan.pending) >= window:
            break

        if seed in covered:
            continue

        found = stored.get(seed)
        usable = found is not None and found.estado in ("activa", "archivada") and set(found.chunks) <= existing

        if usable:
            plan.window.append((seed, n, found))
            covered |= set(found.chunks)
            continue

        if found is not None and found.estado == "fallida" and n < 2 * max(found.recuperaciones, 1):
            continue

        plan.pending.append((seed, n))
        covered.add(seed)

    return plan


def prompt_messages(group: list[dict], name_of) -> list[dict]:

    fragments = "\n\n".join(f"[{i}] ({name_of(c['doc_id'])}) {c['text'].strip()}" for i, c in enumerate(group, 1))
    example = next((m.group(1) for c in group for m in [re.search(r"`([^`]{2,30})`", c["text"])] if m), "HPSS")

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT.format(fragments=fragments, example=example, words=MAX_QUESTION_WORDS)},
    ]


def round_trip(retrieved: list[str], seed: str, group: list[str]) -> bool:

    if seed not in retrieved[:SEED_TOP]:
        return False

    found = sum(1 for cid in group if cid in retrieved[:GROUP_TOP])

    return found * 2 >= len(group)


def overlaps(group: list[str], others: list[list[str]]) -> bool:

    mine = set(group)

    return any(len(mine & set(other)) * 2 > len(mine) for other in others)


def cosine(a: list[float], b: list[float]) -> float:

    return float(sum(x * y for x, y in zip(a, b, strict=True)))


MAX_VARIANTS = 5
USED_SIMILARITY = 0.85
TYPED_SIMILARITY = 0.9
DOCUMENT_ZONES = 3

MULTI_SCHEMA = {
    "type": "object",
    "properties": {"preguntas": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": DOCUMENT_ZONES}},
    "required": ["preguntas"],
}

VARIANT_PROMPT = """Estos fragmentos son de los documentos del usuario:

{fragments}

El usuario ya hizo estas preguntas sobre ellos:
{asked}

Escribe UNA pregunta distinta, que se responda solo con estos fragmentos y que no repita lo que ya preguntó.
- En español neutro, aunque algún fragmento esté en inglés.
- Conserva los términos técnicos tal como aparecen.
- Hasta {words} palabras, sin responderla.

Devuelve {{"pregunta": "..."}}."""

DOCUMENT_PROMPT = """Estas son {zones} zonas distintas del documento {name}:

{fragments}

Escribe una pregunta por zona, en el mismo orden, que se responda solo con esa zona.
- En español neutro, aunque la zona esté en inglés.
- Conserva los términos técnicos tal como aparecen.
- Cada pregunta de hasta {words} palabras, sin responderla.

Devuelve {{"preguntas": ["...", "..."]}}."""


def fragments_text(group: list[dict], name_of) -> str:

    return "\n\n".join(f"[{i}] ({name_of(c['doc_id'])}) {c['text'].strip()}" for i, c in enumerate(group, 1))


def variant_messages(group: list[dict], asked: list[str], name_of) -> list[dict]:

    listed = "\n".join(f"- {q}" for q in asked) or "- (ninguna)"
    content = VARIANT_PROMPT.format(fragments=fragments_text(group, name_of), asked=listed, words=MAX_QUESTION_WORDS)

    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


def document_messages(zones: list[list[dict]], name: str) -> list[dict]:

    fragments = "\n\n".join(
        f"Zona {i}:\n" + "\n".join(c["text"].strip() for c in zone) for i, zone in enumerate(zones, 1)
    )
    content = DOCUMENT_PROMPT.format(zones=len(zones), name=name, fragments=fragments, words=MAX_QUESTION_WORDS)

    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


def parse_questions(raw: str) -> list[str]:

    try:
        values = json.loads(raw).get("preguntas", [])
    except (json.JSONDecodeError, AttributeError):
        values = re.findall(r'"([^"]{8,})"', raw or "")

    return [q for q in (clean_question(v) for v in values if isinstance(v, str)) if q]


def document_zones(chunks: list[dict], vocabulary: Vocabulary, zones: int = DOCUMENT_ZONES) -> list[list[dict]]:

    ordered = sorted(
        (c for c in chunks if alnum_length(c.get("text", "")) >= MIN_CHUNK_ALNUM),
        key=lambda c: int(c.get("chunk_index") or 0),
    )

    if not ordered:
        return []

    size = max(1, -(-len(ordered) // zones))
    parts = [ordered[i : i + size] for i in range(0, len(ordered), size)][:zones]
    result = []

    for part in parts:
        best = max(range(len(part)), key=lambda i: (len(vocabulary.mentioned(part[i]["text"])), len(part[i]["text"]), -i))
        group = [part[best]]

        if best + 1 < len(part):
            group.append(part[best + 1])

        result.append(group)

    return result


def client_slots(
    active: list[dict],
    archived: list[dict],
    variants: dict,
    used: dict,
    window: int = WINDOW,
) -> tuple[list[tuple[dict, int, str]], list[dict]]:

    shown: list[tuple[dict, int, str]] = []
    needs: list[dict] = []

    def free(row: dict) -> list[int]:

        return sorted(n for n in variants.get(row["id"], {}) if n not in used.get(row["id"], set()))

    for row in active:
        available = free(row)

        if available:
            shown.append((row, available[0], variants[row["id"]][available[0]]))
        elif len(variants.get(row["id"], {})) < MAX_VARIANTS:
            needs.append(row)

    for row in sorted(archived, key=lambda r: -r["recuperaciones"]):
        if len(shown) + len(needs) >= window:
            break

        available = free(row)

        if available:
            shown.append((row, available[0], variants[row["id"]][available[0]]))

    return shown[:window], needs
