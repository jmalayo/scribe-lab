from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CORPUS = "corpus"

ROUTES = (
    CORPUS,
    "saludo_cortesia",
    "meta_capacidad",
    "estado_conversacion",
    "reformatear_mostrar",
    "fuera_de_alcance",
    "estadistica_corpus",
    "resumen_documento",
    "tabla_personalizada",
    "conversacion_retroalimentacion",
)

FIXED_ROUTES = ("saludo_cortesia", "meta_capacidad", "fuera_de_alcance", "conversacion_retroalimentacion")
FALLBACK_THRESHOLDS = {
    "saludo_cortesia": 0.90,
    "conversacion_retroalimentacion": 0.60,
    "meta_capacidad": 0.0,
    "fuera_de_alcance": 0.0,
}
FEEDBACK_ANSWER = "Entendido. ¿Quieres que busque más a fondo, te muestre la fuente o retomemos la conversación?"

GREETINGS = frozenset({
    "hola", "holi", "hey", "buenas", "buen dia", "buenos dias", "buenas tardes", "buenas noches",
    "que tal", "como estas", "como esta", "como va", "todo bien", "saludos", "saludos cordiales",
    "muy buenas", "hola de nuevo",
})

CLOSINGS = frozenset({
    "gracias", "muchas gracias", "mil gracias", "gracias por la ayuda", "te agradezco", "me ayudo",
    "me sirvio", "genial", "perfecto", "excelente", "ok", "okay", "vale", "listo", "entendido",
    "chau", "chao", "adios", "hasta luego", "hasta pronto", "nos vemos", "bye",
    "eso es todo", "eso era todo", "eso es todo por hoy", "por ahora es todo",
})

FILLERS = frozenset({"por favor", "de nuevo", "otra vez", "pues", "oe", "bueno"})
META_PHRASES = frozenset({
    "en que puedes ayudarme", "en que me puedes ayudar", "que puedes hacer", "como funcionas", "que sabes hacer",
    "para que sirves", "quien eres", "como te uso", "que puedo preguntarte", "ayuda",
})

EXAMPLE_QUESTION = "¿Qué muestra la tabla de benchmark de workers?"
EXAMPLE_COUNT = "¿Cuántas veces aparece HPSS?"
EXAMPLE_SUMMARY = "Resumen de tagger-music-genesis.md"


@dataclass(frozen=True)
class RouteDecision:
    route: str
    predicted: str
    confidence: float | None
    source: str


def normalize(text: str) -> str:

    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = re.sub(r"(\w)\1{2,}", r"\1", text)

    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip()


def _parts(text: str) -> list[str]:

    pieces = re.split(r"[,.;:!?¡¿\n]+", text)

    return [normalize(p) for p in pieces if normalize(p)]


def _segment(part: str, vocabulary: frozenset[str]) -> list[str] | None:

    words = part.split()
    found: list[list[str] | None] = [[]] + [None] * len(words)

    for end in range(1, len(words) + 1):
        for start in range(end):
            phrase = " ".join(words[start:end])

            if found[start] is not None and phrase in vocabulary:
                found[end] = found[start] + [phrase]
                break

    return found[-1]


def courtesy_kind(text: str) -> str | None:

    if len(normalize(text)) > 60:
        return None

    phrases = []

    for part in _parts(text):
        segmented = _segment(part, GREETINGS | CLOSINGS | FILLERS)

        if segmented is None:
            return None

        phrases.extend(p for p in segmented if p not in FILLERS)

    if not phrases:
        return None

    return "saludo" if all(p in GREETINGS for p in phrases) else "cierre"


def is_meta(text: str) -> bool:

    if len(normalize(text)) > 60:
        return False

    phrases = []

    for part in _parts(text):
        segmented = _segment(part, GREETINGS | META_PHRASES | FILLERS)

        if segmented is None:
            return False

        phrases.extend(segmented)

    return any(p in META_PHRASES for p in phrases)


def _documents_text(documents: list[str]) -> str:

    return ", ".join(f"`{name}`" for name in documents) if documents else "los documentos indexados"


COURTESY_AFTER_TURNS = "¡De nada! Si necesitas algo más de los documentos, aquí estoy."


def fixed_answer(route: str, documents: list[str], courtesy: str | None = None, previous_turns: bool = False) -> str:

    listed = _documents_text(documents)

    if route == "saludo_cortesia" and previous_turns:
        return COURTESY_AFTER_TURNS

    if route == "saludo_cortesia" and courtesy == "cierre":
        return "¡De nada! Si necesitas algo más de los documentos, pregúntame cuando quieras."

    if route in ("saludo_cortesia", "meta_capacidad"):
        return (
            f"¡Hola! Respondo preguntas sobre estos documentos: {listed}. "
            "Busco los fragmentos que hablan del tema y respondo citándolos. Puedes probar con:\n\n"
            f"- una pregunta: «{EXAMPLE_QUESTION}»\n"
            f"- un conteo: «{EXAMPLE_COUNT}»\n"
            f"- un resumen: «{EXAMPLE_SUMMARY}»\n\n"
            "Debajo de cada respuesta con fuentes tienes tres botones: «Mostrar fuente literal», «Ver como tabla» y «¿Dónde nos quedamos?»."
        )

    if route == "conversacion_retroalimentacion":
        return FEEDBACK_ANSWER

    if route == "fuera_de_alcance":
        return (
            f"Solo puedo responder sobre los documentos de este proyecto: {listed}. "
            f"Puedes preguntarme, por ejemplo, «{EXAMPLE_QUESTION}»"
        )

    raise ValueError(f"ruta sin mensaje fijo: {route}")


class RouteClassifier:

    def __init__(self, classes: list[str], coef: np.ndarray, intercept: np.ndarray, min_confidence: float, embedding_model: str):

        unknown = set(classes) - set(ROUTES)

        if unknown:
            raise ValueError(f"rutas desconocidas en el modelo: {sorted(unknown)}")

        self.classes = list(classes)
        self.coef = np.asarray(coef, dtype=np.float32)
        self.intercept = np.asarray(intercept, dtype=np.float32)
        self.min_confidence = float(min_confidence)
        self.embedding_model = embedding_model

    @classmethod
    def load(cls, path: str | Path) -> RouteClassifier:

        data = np.load(path, allow_pickle=False)

        return cls(
            classes=[str(c) for c in data["classes"]],
            coef=data["coef"],
            intercept=data["intercept"],
            min_confidence=float(data["min_confidence"]),
            embedding_model=str(data["embedding_model"]),
        )

    def save(self, path: str | Path) -> None:

        np.savez(
            path,
            classes=np.array(self.classes),
            coef=self.coef,
            intercept=self.intercept,
            min_confidence=np.float32(self.min_confidence),
            embedding_model=np.array(self.embedding_model),
        )

    def probabilities(self, vector) -> np.ndarray:

        logits = self.coef @ np.asarray(vector, dtype=np.float32) + self.intercept
        logits = logits - logits.max()
        exp = np.exp(logits)

        return exp / exp.sum()

    def predict(self, vector) -> tuple[str, float]:

        probs = self.probabilities(vector)
        best = int(probs.argmax())

        return self.classes[best], float(probs[best])


class Router:

    def __init__(
        self,
        classifier: RouteClassifier | None,
        active_routes: tuple[str, ...] = (),
        fallback: RouteClassifier | None = None,
        fallback_routes: tuple[str, ...] = (),
    ):

        inactive = (set(active_routes) | set(fallback_routes)) - set(FIXED_ROUTES)

        if inactive:
            raise ValueError(f"rutas sin implementación: {sorted(inactive)}")

        self.classifier = classifier
        self.active_routes = tuple(active_routes)
        self.fallback = fallback
        self.fallback_routes = tuple(fallback_routes)

    def second_chance(self, vector) -> RouteDecision | None:

        if self.fallback is None or vector is None:
            return None

        predicted, confidence = self.fallback.predict(vector)

        if predicted not in self.fallback_routes or confidence < FALLBACK_THRESHOLDS.get(predicted, 0.0):
            return None

        return RouteDecision(route=predicted, predicted=predicted, confidence=round(confidence, 4), source="segunda_oportunidad")

    def by_rule(self, question: str) -> RouteDecision | None:

        if is_meta(question):
            return RouteDecision(route="meta_capacidad", predicted="meta_capacidad", confidence=1.0, source="regla")

        if courtesy_kind(question) is None:
            return None

        return RouteDecision(route="saludo_cortesia", predicted="saludo_cortesia", confidence=1.0, source="regla")

    def by_vector(self, vector) -> RouteDecision:

        if self.classifier is None:
            return RouteDecision(route=CORPUS, predicted=CORPUS, confidence=None, source="sin_clasificador")

        predicted, confidence = self.classifier.predict(vector)
        confident = confidence >= self.classifier.min_confidence
        route = predicted if confident and predicted in self.active_routes else CORPUS

        return RouteDecision(route=route, predicted=predicted, confidence=round(confidence, 4), source="clasificador")
