from __future__ import annotations

import re
from textwrap import dedent

SUMMARY_PROMPT = dedent("""
    Resume el documento usando ÚNICAMENTE su texto. No uses conocimiento general.

    Escribe entre 6 y 10 viñetas con los puntos más importantes: de qué trata, resultados con sus cifras, decisiones y limitaciones. Si el documento dice que es histórico, que es un plan o que algo no se ejecutó, dilo en la primera viñeta.

    Documento: {name}

    {text}

    Responde en español, solo con las viñetas:
    """).strip()

SECTION_PROMPT = dedent("""
    Resume esta sección del documento usando ÚNICAMENTE su texto. No uses conocimiento general.

    Escribe una o dos viñetas con lo más importante de la sección. Copia las cifras tal como aparecen. Si la sección dice que algo es histórico, que se reemplazó o que no se ejecutó, dilo.

    Documento: {name}
    Sección: {title}

    {text}

    Responde en español, solo con las viñetas:
    """).strip()

MIN_SECTION_CHARS = 200
SECTION_RE = re.compile(r"^## ", re.MULTILINE)
BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ¿«`])")


def summary_prompt(name: str, text: str) -> str:

    return SUMMARY_PROMPT.format(name=name, text=text)


def generate_summary(llm, name: str, text: str) -> str:

    return llm.chat([{"role": "user", "content": summary_prompt(name, text)}]).text


def sections(text: str) -> list[tuple[str, str]]:

    parts = SECTION_RE.split(text)
    result = [("Introducción", parts[0].strip())]

    for part in parts[1:]:
        title, _, body = part.partition("\n")
        result.append((title.strip(), body.strip()))

    return [(title, body) for title, body in result if len(body) >= MIN_SECTION_CHARS]


def generate_summary_by_section(llm, name: str, text: str) -> str:

    bullets = []

    for title, body in sections(text):
        prompt = SECTION_PROMPT.format(name=name, title=title, text=body)
        bullets.append(llm.chat([{"role": "user", "content": prompt}]).text)

    return "\n".join(bullets)


def claims(summary: str) -> list[str]:

    items = []

    for line in summary.splitlines():
        line = BULLET_RE.sub("", line).strip().strip("*").strip()

        if len(line) < 3 or line.endswith(":") or line.startswith("```"):
            continue

        items.extend(s.strip() for s in SENTENCE_RE.split(line) if s.strip())

    return items


def render(name: str, summary: str) -> str:

    return f"Resumen de `{name}` (preparado y revisado a mano, no generado en la consulta):\n\n{summary}"


REVIEWED_DIR = "revisados"
DOCUMENT_NAME_RE = re.compile(r"^[\w.-]+\.md$")


def reviewed_summary(summaries_dir: str, document: str) -> str | None:

    from pathlib import Path

    if not DOCUMENT_NAME_RE.match(document):
        return None

    path = Path(summaries_dir) / REVIEWED_DIR / document

    return path.read_text(encoding="utf-8").strip() if path.is_file() else None
