# scribe-lab

![ci](https://github.com/jmalayo/scribe-lab/actions/workflows/ci.yml/badge.svg?branch=main)

**Sistema RAG (Retrieval-Augmented Generation) en español, en el que cada decisión del pipeline se tomó con un experimento medido.**

scribe-lab responde preguntas sobre un corpus técnico propio (`music-tagger`, [audio-intensity-lab](https://github.com/jmalayo/audio-intensity-lab)) y cita los fragmentos que usó. El proyecto tiene dos partes:

- **Un laboratorio** (`experiments/`) con nueve experimentos incrementales: chunking, búsqueda híbrida, reranking, evaluación de respuestas, agente, memoria conversacional, abstención y enrutamiento. Cada uno se evalúa contra un set de 135 preguntas con respuestas conocidas (*gold spans*), con pruebas estadísticas pareadas y una regla de decisión fijada de antemano.
- **Un servicio HTTP** (`app/`) que sirve el pipeline ganador, con memoria conversacional, historial de chats, pasos en vivo por SSE, exploración de documentos, API keys, trazas y un canario diario.
- **Un despliegue en AWS** (`infra/`, `.github/workflows/cd.yml`): la infraestructura está en Terraform y la entrega es continua, con una prueba de humo y vuelta atrás automática.

> El detalle completo (cada experimento, cada endpoint, la matemática y la estructura) está en **[LABORATORIO.md](LABORATORIO.md)**, y las capturas de la interfaz en **[EVIDENCIA.md](EVIDENCIA.md)**.



## Índice

- [Resultados](#resultados)
- [Arquitectura](#arquitectura)
- [Despliegue](#despliegue)
- [Inicio rápido](#inicio-rápido)
- [Stack](#stack)
- [Cómo se evalúa](#cómo-se-evalúa)
- [Calidad y CI](#calidad-y-ci)
- [Estructura](#estructura)



## Resultados

Todas las cifras son sobre las 135 preguntas, salvo que se indique otra cosa. El techo de `recall@10` es 115/135 = 0.852, porque 20 preguntas no tienen respuesta en el corpus.


| N.º | Pregunta del experimento                       | Resultado                                                                                                                                                              | Decisión                                         |
| --- | ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| 1   | ¿Qué tamaño y solapamiento de chunk?           | `293/25%` → `recall@10` 0.637, `mrr@10` 0.408                                                                                                                          | **Adoptado**                                     |
| 2   | ¿Búsqueda densa, BM25 o fusión?                | `hybrid_rrf` 0.659 contra `dense` 0.637 (McNemar p=0.581)                                                                                                              | **Adoptado** `hybrid_rrf`                        |
| 3   | ¿Sirve un reranker?                            | `bge-reranker-v2-m3` sube de 0.659 a 0.733 (gana 11, pierde 1; p=0.006)                                                                                                | Fuera del servicio: 4.05 s de p50 en CPU         |
| 4   | ¿Cómo evaluar las respuestas?                  | Los jueces LLM no coinciden entre sí (23 a 31 %). Contra la etiqueta humana por oración, los detectores encuentran 14 de 17 oraciones problemáticas con precisión 0.30 | Capas implementadas, desactivadas en el servicio |
| 5   | ¿Un agente supera al pipeline fijo?            | 34 de 115 contra 41; 1995 tokens contra 969; p=0.453                                                                                                                   | **Se queda el pipeline**                         |
| 6   | ¿Cómo usar el historial del chat?              | La pregunta reescrita, con búsqueda doble y RRF, recupera 24 de 28 seguimientos contra 18 del literal (p=0.031, `dev`)                                                 | **Adoptado**                                     |
| 7   | ¿Abstenerse según el score de recuperación?    | Ningún score evita una alucinación; el LLM ya se abstiene en 17 de 20                                                                                                  | No se adopta                                     |
| 8   | ¿Enrutar las preguntas por tipo?               | El clasificador no cumple su regla de adopción                                                                                                                         | Solo los saludos se resuelven por regla          |
| 9   | ¿Tratar aparte las preguntas sobre el sistema? | La excepción en el prompt desvía 94 de 130 preguntas de contenido                                                                                                      | No se adopta                                     |


**Pipeline servido:** chunking `293/25%` → `hybrid_rrf` top-10 → `llama3.2:3b`, sin reranker, con memoria conversacional. Un gate en CI reproduce su `recall@10` de 0.659 y bloquea los cambios que lo empeoran de forma significativa.

## Arquitectura

```mermaid
flowchart LR
    C["Clientes<br/>front web · servidor MCP · canario n8n"] -->|X-API-Key| API["API FastAPI<br/>:1013"]
    API --> RW["Reescritura con historial<br/>llama3.2:3b"]
    RW --> HY["Búsqueda híbrida<br/>densa + BM25 → RRF top-10"]
    HY --> Q[("Qdrant<br/>corpus + documentos del usuario")]
    HY --> TEI["TEI<br/>embeddings"]
    HY --> LLM["Ollama<br/>llama3.2:3b"]
    LLM --> API
    API --> PG[("Postgres<br/>consultas · sesiones · feedback")]
    API --> PH["Phoenix<br/>trazas OpenTelemetry"]
    CORPUS["corpus_demo/"] --> IDX["Indexador incremental"]
    IDX --> Q
```



- **Indexado incremental:** solo se embeben los chunks nuevos o editados. Si cambia la configuración del índice, se reconstruye en otra colección y se mueve el alias, conservando la anterior para volver atrás.
- **Aislamiento:** los documentos que sube cada usuario viven en una colección aparte, y solo entran en sus propias búsquedas.
- **Proveedor del modelo:** Ollama en local. Bedrock (API Converse) está implementado con la misma interfaz, y `provider: none` sirve solo la recuperación.



## Despliegue

El mismo código (`app/` y `shared/`) corre en dos entornos. Cada uno tiene su propia configuración del pipeline y su propia imagen.


|                 | Local                                                   | Nube                                                                                                                   |
| --------------- | ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Cómo se levanta | `docker-compose-prod.yml`                               | Lambda `scribe-lab-api` en `us-east-2`, creada con Terraform                                                           |
| Imagen          | `[app/Dockerfile](app/Dockerfile)`                      | `[app/Dockerfile.lambda](app/Dockerfile.lambda)`, con FastAPI detrás de Mangum                                         |
| Configuración   | `[pipeline.yaml](app/config/pipeline.yaml)`             | `[pipeline-cloud.yaml](app/config/pipeline-cloud.yaml)`                                                                |
| Recuperación    | `hybrid_rrf` top-10                                     | `hybrid_rrf` top-10 (el mismo pipeline)                                                                                |
| Embeddings      | TEI                                                     | ONNX int8 dentro de la imagen                                                                                          |
| Vectores        | Qdrant en contenedor                                    | Qdrant Cloud                                                                                                           |
| Generación      | Ollama `llama3.2:3b` en GPU, con memoria conversacional | No genera (`provider: none`): sirve `/v1/retrieve`, y `/v1/query` responde 503. El proveedor Bedrock está implementado |
| API keys        | Hashes en Postgres                                      | Hashes en SSM Parameter Store                                                                                          |
| Observabilidad  | Logs JSON, Phoenix y canario n8n                        | CloudWatch Logs, alarmas por correo y presupuestos                                                                     |


**En la nube, el modelo int8 rinde igual que la línea base:** `recall@10` 0.667 contra 0.659 (gana 2 preguntas y pierde 1, McNemar p=1.0).

### Flujo de entrega

Un cambio llega a producción solo si pasa la calidad del código y, cuando corresponde, la del retrieval. La publicación se hace con un tag.

```mermaid
flowchart TD
    A["Cambio en el código"] --> B["Pull request hacia main"]
    B --> C["CI<br/>ruff · lint-imports · tests unitarios · integración"]
    B -->|"etiqueta eval"| D["Gate de evaluación<br/>135 preguntas · McNemar contra la línea base"]
    C --> E["main"]
    D --> E
    E --> F["Tag v*"]
    F --> G["cd.yml"]
    G --> H["Construye la imagen de la Lambda"]
    H --> I{"Trivy<br/>¿vulnerabilidad crítica?"}
    I -->|"sí"| X1["Se frena el despliegue"]
    I -->|"no"| J["Sube a ECR y publica una versión nueva"]
    J --> K{"Invoca la versión<br/>¿/health = 200?"}
    K -->|"no"| X2["live no se mueve"]
    K -->|"sí"| L["Alias live → versión nueva"]
    L --> M{"URL pública<br/>¿/health 200 y sin clave 401?"}
    M -->|"sí"| N["En producción"]
    M -->|"no"| X3["live vuelve a la versión anterior"]
```



- **Prueba antes de publicar:** `cd.yml` invoca la versión nueva antes de mover `live`. Así, la espera del primer arranque tras una imagen nueva (unos 45 s) no la sufre quien usa la URL.
- **Vuelta atrás a mano:** *Actions → cd → Run workflow*, con el número de versión en `rollback_to`.



### Topología en la nube

```mermaid
flowchart LR
    C["Clientes"] -->|"X-API-Key"| U["Function URL<br/>alias live"]
    U --> L["Lambda scribe-lab-api<br/>FastAPI + Mangum · ONNX int8<br/>concurrencia máxima 5"]
    L --> Q[("Qdrant Cloud<br/>corpus_demo · 400 chunks")]
    L --> S["SSM Parameter Store<br/>URL y clave de Qdrant · hashes de API keys"]
    L --> W["CloudWatch Logs<br/>7 días"]
    W --> A["Alarmas de errores y de rechazos<br/>→ SNS → correo"]
    B["Presupuestos de USD 1 y USD 10"] --> A2["Aviso por correo"]
    E[("ECR<br/>últimas 5 imágenes")] -.-> L
```



- **Todo en código:** `[infra/](infra/)` crea en Terraform el repositorio ECR, el grupo de logs, un rol IAM que solo escribe logs y lee `/scribe-lab/`* de SSM, la Lambda con su alias `live` y su URL pública, y los avisos. `terraform destroy` lo borra entero.
- **Freno contra abuso:** la concurrencia reservada limita la Lambda a 5 instancias a la vez. Los presupuestos solo avisan, no cortan el gasto.
- **Sin costo fijo:** no hay NAT Gateway, balanceador, API Gateway ni Secrets Manager. Un workflow semanal (`[qdrant-keepalive.yml](.github/workflows/qdrant-keepalive.yml)`) mantiene activo el clúster de Qdrant Cloud.
- **Tiempos medidos:** una instancia nueva responde en unos 6.7 s con la imagen en caché, y una caliente en 30 ms dentro de AWS (0.4 s desde fuera).

El paso a paso del despliegue está en `[infra/README.md](infra/README.md)`, y el detalle en [LABORATORIO.md](LABORATORIO.md#despliegue-en-aws).

## Inicio rápido

**Requisitos:** Docker, una GPU NVIDIA con el driver y el [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), y unos 470 MB para el modelo de embeddings. Se comprueba con:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

**1. Descargar el modelo de embeddings.** TEI corre sin conexión (`HF_HUB_OFFLINE=1`), así que el modelo debe estar en `./embedder_cache/` antes de levantar el stack:

```bash
huggingface-cli download sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --local-dir ./embedder_cache/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2 \
  --include "*.safetensors" "*.json" "sentencepiece.bpe.model" "tokenizer*" "1_Pooling/*" "2_Dense/*"
```

> Sin `--include`, el comando descarga todos los formatos del repositorio (pytorch, tensorflow, onnx ×6, openvino ×2), unos **4.4 GB**, cuando TEI solo usa el safetensors y el tokenizer. Con el filtro baja a **~470 MB**.

**2. Levantar el servicio.** Esto inicia Qdrant, TEI, Ollama, el indexador, las migraciones y la API en el puerto 1013:

```bash
docker compose -f docker-compose-prod.yml up -d
```

**3. Crear una API key.** La clave se muestra una sola vez:

```bash
docker compose -f docker-compose-prod.yml exec -e KEY_ACTION=create -e KEY_OWNER=demo app python -m app.manage_keys
```

**4. Preguntar:**

```bash
curl -s http://localhost:1013/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <tu-clave>" \
  -d '{"question": "¿Cuántas canciones tiene el dataset del benchmark?"}'
```

La respuesta trae `answer`, las fuentes citadas (`citations`), las latencias por etapa, los tokens usados y un `consulta_id` para enviar feedback. Con `history` o `session_id`, la pregunta se reescribe con el contexto del chat.


| Endpoint                                                                                                 | Para qué                                |
| -------------------------------------------------------------------------------------------------------- | --------------------------------------- |
| `POST /v1/query`                                                                                         | Pregunta y respuesta con fuentes        |
| `POST /v1/query/events`                                                                                  | Lo mismo, con los pasos en vivo por SSE |
| `POST /v1/retrieve`                                                                                      | Solo la recuperación, sin LLM           |
| `POST /v1/feedback`                                                                                      | Valoración de una respuesta             |
| `/v1/sessions`                                                                                           | Chats guardados por cliente             |
| `/v1/documentos`, `/v1/resumenes`, `/v1/temas`, `/v1/carpetas`, `/v1/vocabulario`, `/v1/preguntas-clave` | Explorar documentos                     |
| `GET /health`, `GET /ready`                                                                              | Estado del servicio                     |


La referencia de cada endpoint está en [LABORATORIO.md](LABORATORIO.md#servicio-app).

## Stack


| Pieza                                         | Uso                                                                            |
| --------------------------------------------- | ------------------------------------------------------------------------------ |
| **FastAPI**                                   | API del servicio, y los detectores LettuceDetect y NLI                         |
| **Qdrant** `v1.19.1`                          | Búsqueda densa                                                                 |
| **Text Embeddings Inference**                 | Embeddings con `paraphrase-multilingual-MiniLM-L12-v2`                         |
| **Ollama** / **Bedrock**                      | LLM de generación y de juez                                                    |
| **Postgres 17** + Alembic + SQLAlchemy        | Consultas, sesiones, feedback y resultados de evaluación                       |
| **MLflow**                                    | Tracking de cada corrida de cada experimento                                   |
| **Arize Phoenix**                             | Trazas OpenTelemetry con atributos OpenInference                               |
| **n8n**                                       | Canario diario contra `/v1/query`                                              |
| **LangGraph** + **MCP**                       | Agente del experimento N.º 5 y servidor MCP (`buscar_documentos`, `preguntar`) |
| **LettuceDetect**, **mDeBERTa NLI**           | Detección de oraciones sin sustento                                            |
| **AWS Lambda**, ECR, SSM, CloudWatch, Budgets | Despliegue en la nube                                                          |
| **Terraform**                                 | Infraestructura como código                                                    |
| **GitHub Actions** + Trivy                    | CI, gate de evaluación y entrega continua                                      |
| **Qdrant Cloud** + ONNX Runtime               | Vectores y embeddings int8 en la nube                                          |


Los puertos y las versiones de cada servicio están en [LABORATORIO.md](LABORATORIO.md#stack-y-versiones-fijadas).

## Cómo se evalúa

- **Set de 135 preguntas** con gold spans en `[shared/eval/questions/](shared/eval/questions/)`: 37 simples, 55 comparativas dentro de un documento, 23 comparativas entre documentos y 20 sin respuesta.
- **Criterio de acierto auditado:** coincidencia difusa del gold span en el chunk (Levenshtein ≥ 0.8, cobertura ≥ 0.9), en `[EVAL_METHODOLOGY.md](shared/eval/EVAL_METHODOLOGY.md)`.
- **Regla de decisión fijada de antemano:** `recall@10` con desempate por `mrr@10`, escrita antes de ver los resultados.
- **Estadística:** McNemar exacto para comparar métodos sobre las mismas preguntas, intervalos de Wilson y bootstrap, y AUROC para los detectores. Su potencia fijó el tamaño del set.
- **Etiqueta humana:** el juez `qwen3:8b` coincide con ella en 197 de 270 veredictos (kappa 0.635).

La explicación de cada técnica, con la pregunta que responde, está en [LABORATORIO.md](LABORATORIO.md#matemática-usada-en-el-proyecto).

## Calidad y CI

- **CI en cada push:** `ruff check .`, `lint-imports` (el código de producción no puede importar el de laboratorio) y los tests unitarios. Falla si las métricas o el retrieval bajan de 80 % de cobertura.
- **Tests de integración:** migraciones, API, indexado, búsqueda y servidor MCP contra Postgres 17 y Qdrant reales.
- **Gate de evaluación:** compara el acierto por pregunta contra la línea base con McNemar exacto (p < 0.05).

```bash
pip install -r requirements.txt
pre-commit install
pytest tests/unit --cov=shared --cov-report=term-missing
```



## Estructura

```text
rag-system-lab/
├── app/                  Servicio FastAPI, indexador incremental y configuración del pipeline
├── shared/               Ingesta, retrieval, pipeline, clientes LLM y set de evaluación
├── corpus_demo/          Corpus que indexa el servicio
│
├── experiments/          Un experimento por carpeta, cada uno con su README
│
├── agent/                Agente LangGraph
├── mcp_server/           Servidor MCP por stdio
├── detector/             Servicios LettuceDetect y NLI
│
├── migrations/           Alembic en dos ramas: evaluación y servicio
├── n8n/                  Flujo del canario diario
├── infra/                Terraform de AWS: ECR, Lambda, IAM, logs y avisos
├── .github/workflows/    CI, gate de evaluación, entrega continua y keepalive de Qdrant
│
└── tests/                Tests unitarios, de datos y de integración
```

El detalle de cada carpeta está en [LABORATORIO.md](LABORATORIO.md#estructura-del-repositorio).