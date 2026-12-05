from __future__ import annotations

import json
import re
from dataclasses import dataclass

ANSWER_STATES = ("respondida", "parcial", "no_se")
INVALID = "invalido"
SUGGESTED_DOCUMENTS = 2

ANSWER_SCHEMA = {
    "type": "object",
    "required": ["estado", "respuesta", "falta", "tema"],
    "properties": {
        "estado": {"type": "string", "enum": list(ANSWER_STATES)},
        "respuesta": {"type": "string"},
        "falta": {"type": "string"},
        "tema": {"type": "string"},
    },
}


BINARY_SCHEMA = {
    "type": "object",
    "required": ["estado", "respuesta"],
    "properties": {
        "estado": {"type": "string", "enum": ["respondida", "no_se"]},
        "respuesta": {"type": "string"},
    },
}

SCHEMAS = {"v2": ANSWER_SCHEMA, "v2a": BINARY_SCHEMA, "v2b": BINARY_SCHEMA}


@dataclass(frozen=True)
class StructuredAnswer:
    state: str
    answer: str
    missing: str
    topic: str


def parse_structured(raw: str) -> StructuredAnswer:

    match = re.search(r"\{.*\}", raw or "", re.DOTALL)

    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        data = None

    if not isinstance(data, dict) or data.get("estado") not in ANSWER_STATES:
        return StructuredAnswer(state=INVALID, answer=(raw or "").strip(), missing="", topic="")

    text = lambda key: str(data.get(key) or "").strip()  # noqa: E731
    state = data["estado"] if text("respuesta") else "no_se"

    return StructuredAnswer(state=state, answer=text("respuesta"), missing=text("falta"), topic=text("tema"))


def closest_documents(chunks: list[dict], limit: int = SUGGESTED_DOCUMENTS) -> list[str]:

    names: list[str] = []

    for chunk in chunks:
        name = chunk["doc_id"].rsplit("/", 1)[-1]

        if name not in names:
            names.append(name)

    return names[:limit]


def no_answer_text(topic: str, documents: list[str]) -> str:

    subject = f"«{topic}»" if topic else "esto"
    text = f"No encontré información sobre {subject} en los documentos."

    if documents:
        listed = ", ".join(f"`{name}`" for name in documents)
        text += f" Los más cercanos son: {listed}. ¿Quieres que te muestre algo de ellos?"

    return text


def render(parsed: StructuredAnswer, chunks: list[dict]) -> str:

    if parsed.state == "no_se":
        return no_answer_text(parsed.topic, closest_documents(chunks))

    if parsed.state == "parcial" and parsed.missing:
        return f"{parsed.answer}\n\nLo que no está en los documentos: {parsed.missing}"

    return parsed.answer
