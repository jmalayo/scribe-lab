from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from shared.eval.grounding import GroundingResult


class HistoryTurn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(max_length=8000)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)
    session_id: UUID | None = None
    reemplaza_consulta_id: UUID | None = None
    a_fondo: bool = False
    pregunta_clave_id: UUID | None = None
    pregunta_clave_variante: int | None = Field(default=None, ge=1, le=5)


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    chunk_index: int | None = None
    score: float | None = None
    text: str
    tables: list[str] = []


class Usage(BaseModel):
    tokens_in: int | None = None
    tokens_out: int | None = None


class Suggestion(BaseModel):
    ruta: str
    texto: str
    documento: str | None = None


class QueryResponse(BaseModel):
    consulta_id: UUID
    answer: str
    abstained: bool
    citations: list[Citation]
    grounding: GroundingResult | None
    latency_ms: float
    latencies_ms: dict[str, float]
    usage: Usage
    provider: str | None
    model: str | None
    pipeline_version: str
    prompt_version: str
    rewritten_question: str | None = None
    route: str | None = None
    route_confidence: float | None = None
    answer_status: str | None = None
    suggestion: Suggestion | None = None


class RetrieveResponse(BaseModel):
    chunks: list[Citation]
    latency_ms: float
    latencies_ms: dict[str, float]
    pipeline_version: str


class FeedbackRequest(BaseModel):
    consulta_id: UUID
    valor: Literal[1, -1]
    comentario: str | None = Field(default=None, max_length=2000)


class SessionSummary(BaseModel):
    id: UUID
    titulo: str | None
    creada_en: datetime
    actualizada_en: datetime
    turnos: int


class SessionCitation(BaseModel):
    chunk_id: str
    doc_id: str
    score: float | None
    texto: str | None
    tablas: list[str]


class SessionTurn(BaseModel):
    consulta_id: UUID
    turno: int | None
    pregunta: str
    respuesta: str | None
    abstencion: bool | None
    citas: list[SessionCitation]
    creada_en: datetime
    pregunta_reescrita: str | None = None
    tokens_entrada: int | None = None
    tokens_salida: int | None = None
    proveedor: str | None = None
    modelo: str | None = None
    pipeline_version: str | None = None
    prompt_version: str | None = None
    ruta: str | None = None
    ruta_confianza: float | None = None
    latencias_ms: dict[str, float] = {}


class SessionDetail(BaseModel):
    id: UUID
    titulo: str | None
    turnos: list[SessionTurn]


class DocumentSummary(BaseModel):
    documento: str
    markdown: str


class FollowupResponse(BaseModel):
    tipo: str
    markdown: str
    encontrado: bool


class SessionRename(BaseModel):
    titulo: str = Field(min_length=1, max_length=80)


class ExploreDocument(BaseModel):
    id: str
    nombre: str
    descripcion: str
    palabras: int
    fragmentos: int
    fragmentos_usados: int
    recuperaciones: int
    temas: list[str]
    propio: bool
    vista_previa: str = ""


class ExploreDocumentDetail(ExploreDocument):
    markdown: str


class ExploreFragment(BaseModel):
    chunk_id: str
    n: int
    texto: str
    tablas: list[str]
    recuperaciones: int


class ExploreSummary(BaseModel):
    id: str
    titulo: str
    markdown: str
    propio: bool


class ExploreTopic(BaseModel):
    termino: str
    clave: str
    menciones: int
    documentos: list[str]
    origen: Literal["busquedas", "corpus", "propio"]
    concepto: str | None = None


class ExploreFolder(BaseModel):
    id: UUID
    nombre: str
    documentos: list[str]
    creada_en: datetime
    actualizada_en: datetime


class FolderName(BaseModel):
    nombre: str = Field(min_length=1, max_length=80)


class VocabularyTerm(BaseModel):
    id: UUID
    termino: str
    clave: str
    concepto: str | None
    accion: Literal["agregado", "oculto"]


class VocabularyCreate(BaseModel):
    termino: str = Field(min_length=1, max_length=80)
    concepto: str | None = Field(default=None, max_length=500)
    accion: Literal["agregado", "oculto"] = "agregado"


class VocabularyUpdate(BaseModel):
    termino: str | None = Field(default=None, min_length=1, max_length=80)
    concepto: str | None = Field(default=None, max_length=500)
    accion: Literal["agregado", "oculto"] | None = None


class DocumentUpload(BaseModel):
    nombre: str = Field(min_length=4, max_length=123)
    markdown: str = Field(min_length=1)


class SummaryCreate(BaseModel):
    titulo: str = Field(min_length=1, max_length=80)
    markdown: str = Field(min_length=1, max_length=50_000)


class SummaryUpdate(BaseModel):
    titulo: str | None = Field(default=None, min_length=1, max_length=80)
    markdown: str | None = Field(default=None, min_length=1, max_length=50_000)


class KeyQuestionFragment(BaseModel):
    chunk_id: str
    doc_id: str
    n: int
    texto: str | None = None
    tablas: list[str] | None = None
    recuperaciones: int | None = None


class KeyQuestion(BaseModel):
    id: str
    texto: str
    variante: int = 1
    fragmentos: list[KeyQuestionFragment]
    documentos: list[str]
    recuperaciones: int


class KeyQuestionWindow(BaseModel):
    preguntas: list[KeyQuestion]
    actualizando: bool
    reformulando: bool = False


class GeneratedQuestion(BaseModel):
    texto: str
    fragmentos: list[KeyQuestionFragment]
    documentos: list[str]


class ExploreSummaryItem(BaseModel):
    id: str
    doc_id: str
    titulo: str
    puntos: list[str]
    propio: bool
