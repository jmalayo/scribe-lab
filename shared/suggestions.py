from __future__ import annotations

from shared.corpus_stats import ALL_DOCUMENTS, detect_document

SUGGESTED_ROUTES = ("resumen_documento", "tabla_personalizada")
MIN_CONFIDENCE = 0.90
SERVED_ROUTE = "corpus"


def suggest(route: str | None, predicted: str | None, confidence: float | None, question: str, documents: list[str]) -> dict | None:

    if route != SERVED_ROUTE or predicted not in SUGGESTED_ROUTES or confidence is None or confidence < MIN_CONFIDENCE:
        return None

    if predicted == "resumen_documento":
        document = detect_document(question, documents)

        if document == ALL_DOCUMENTS:
            return None

        return {"ruta": predicted, "texto": f"¿Querías el resumen de `{document}`?", "documento": document}

    return {"ruta": predicted, "texto": "¿Querías ver como tabla lo que encontré?", "documento": None}
