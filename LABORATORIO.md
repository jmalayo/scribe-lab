# Laboratorio: detalle técnico de scribe-lab

[← Volver al README](README.md)

Este documento reúne el detalle de scribe-lab: el set de evaluación, cada experimento con sus cifras, el servicio y su operación, la matemática usada y la estructura del repositorio. El README es la portada; este archivo es la referencia completa.

## Índice

- [Set de evaluación](#set-de-evaluación)
- [Pipeline servido y cómo se eligió](#pipeline-servido-y-cómo-se-eligió)
- [Experimentos](#experimentos)
- [Servicio `app/`](#servicio-app)
- [Operación](#operación)
- [Despliegue en AWS](#despliegue-en-aws)
- [Explorar documentos y preguntas clave](#explorar-documentos-y-preguntas-clave)
- [Enrutador de preguntas](#enrutador-de-preguntas)
- [Capas anti-alucinación](#capas-anti-alucinación)
- [Base de evaluación en Postgres](#base-de-evaluación-en-postgres)
- [Matemática usada en el proyecto](#matemática-usada-en-el-proyecto)
- [Calidad, tests y CI](#calidad-tests-y-ci)
- [Stack y versiones fijadas](#stack-y-versiones-fijadas)
- [Estructura del repositorio](#estructura-del-repositorio)

## Set de evaluación

- **135 preguntas sobre los 5 documentos de [`corpus_demo/music-tagger/`](corpus_demo/)**, con un archivo por tipo en [`shared/eval/questions/`](shared/eval/questions/):

  | Tipo | Preguntas |
  |---|---:|
  | `simple` | 37 |
  | `comparativa_mismo_doc` | 55 |
  | `comparativa_entre_docs` | 23 |
  | `sin_respuesta` | 20 |

- Cada pregunta tiene su respuesta conocida como *gold span*: un tramo literal del corpus.
- El tamaño de cada tipo sale de la regla de decisión del experimento N.º 5 (potencia del McNemar exacto e intervalos de Wilson).
- **El `recall@k` se calcula sobre las 135 preguntas, con un techo de 115/135 = 0.852**, porque las 20 `sin_respuesta` no pueden acertar.
- Los experimentos 1 a 3 y 5 están medidos con este set. El 4 se midió con el set anterior de 34 preguntas, cuyo techo era 31/34 = 0.912. Las corridas de 34 preguntas siguen en MLflow y en los `results.json` de cada experimento, y las de 135 están en experimentos y archivos con sufijo `_135q`.
- El criterio de acierto está en [`shared/eval/EVAL_METHODOLOGY.md`](shared/eval/EVAL_METHODOLOGY.md).

## Pipeline servido y cómo se eligió

**Chunking `293/25%` → `hybrid_rrf` top-10, sin reranker, con memoria conversacional.** La configuración vive en [`app/config/pipeline.yaml`](app/config/pipeline.yaml). La genera [`experiments/export_best_config.py`](experiments/export_best_config.py) desde MLflow, y la app no consulta MLflow.

- Con las 135 preguntas, la regla de decisión (`recall@10`, desempate por `mrr@10`) eligió `hybrid_rrf` sobre `dense`: 0.659 contra 0.637, sin diferencia significativa.
- El reranker `bge-reranker-v2-m3` sube `recall@10` a 0.733. Frente a la configuración anterior gana 14 preguntas y pierde 1 (McNemar p=0.001).
- Aun así, el reranker queda fuera del servicio: en CPU tarda unos 4 s por consulta, y los ~190 ms del experimento se midieron en GPU. En la nube tampoco se usa, porque la Lambda no tiene GPU (`reranker: off`). Las opciones y pruebas están en la tabla de [`experiments/reranking/docs/README.md`](experiments/reranking/docs/README.md).

## Experimentos

Cada experimento documenta su resultado en su propio README, con sus fases en `PHASES.md` y su análisis en `ANALYSIS.md` cuando corresponde.

### N.º 1: chunking

[`experiments/chunking/docs/README.md`](experiments/chunking/docs/README.md) · configuración final en [`results/best_config_135q.json`](experiments/chunking/results/best_config_135q.json)

- Resuelto en 6 fases; la última es el recálculo con las 135 preguntas.
- **Mejor configuración** (dinámica, con las tablas separadas del embedding, evaluada con `fuzzy_actual`): `chunk_size=293`, `overlap=25%` → `recall@10=0.637`, `mrr@10=0.408`.
- Con 34 preguntas ganaba `284/25%` (`recall@10=0.765`); sobre las 135 las dos rinden igual (McNemar 1/1).
- La métrica de decisión es `recall@10`, porque el pipeline le pasa 10 chunks al LLM. El criterio de acierto y el ground truth están auditados en [`EVAL_METHODOLOGY.md`](shared/eval/EVAL_METHODOLOGY.md).
- Reemplaza la configuración `512/25%` de la fase 1 (`recall@5=0.471`), que no era válida: el embedder la truncaba en silencio al pasar su límite de tokens (ver el `ANALYSIS.md` del experimento).

### N.º 2: búsqueda híbrida

[`experiments/hybrid-search/docs/README.md`](experiments/hybrid-search/docs/README.md) · resultados en [`results/results_135q.json`](experiments/hybrid-search/results/results_135q.json)

- Resuelto en 5 fases; la última es el recálculo con las 135 preguntas.
- **Mejor método:** `hybrid_rrf` → `recall@10=0.659`, `mrr@10=0.466`, sobre el chunking `293/25%`.
- Frente a `dense` (0.637) acierta 8 preguntas más y 5 menos, sin diferencia significativa (McNemar p=0.581). Con 34 preguntas había ganado `dense` por desempate en `mrr@10`.

### N.º 3: reranking

[`experiments/reranking/docs/README.md`](experiments/reranking/docs/README.md) · resultados en [`results/results_135q.json`](experiments/reranking/results/results_135q.json) y pruebas pareadas en [`results/paired_135q.json`](experiments/reranking/results/paired_135q.json)

- Resuelto en 6 fases; la última es el recálculo con las 135 preguntas.
- Sobre los 20 candidatos de `hybrid_rrf`, `BAAI/bge-reranker-v2-m3` sube `recall@10` de 0.659 a 0.733 (gana 11 preguntas y pierde 1, McNemar p=0.006) y `mrr@10` de 0.469 a 0.592.
- **No entra en el servicio:** en CPU tarda 4.05 s de p50 por consulta ([`results/latency_cpu_135q.json`](experiments/reranking/results/latency_cpu_135q.json)), contra ~190 ms en GPU. En la nube tampoco se usa, porque la Lambda no tiene GPU.

### N.º 4: evaluación de respuestas

[`experiments/evaluation/docs/README.md`](experiments/evaluation/docs/README.md)

- **Fase 1:** auto-juicio contra juicio cruzado entre `llama3.2:3b` y `deepseek-r1:7b`. Los jueces no coinciden entre sí (acuerdo en groundedness de 23 a 31 %), así que un `TRUE`/`FALSE` por respuesta no sirve como referencia.
- **Fase 2:** respuestas de `llama3.1:8b` generadas con el retrieval vigente y etiquetadas a mano por oración. Contra esa etiqueta se midieron detectores especializados: LettuceDetect, NLI con mDeBERTa y `qwen3:8b` como juez de relevancia. Los resultados están en [Capas anti-alucinación](#capas-anti-alucinación).

### N.º 5: agente contra pipeline fijo

[`experiments/agent/docs/README.md`](experiments/agent/docs/README.md) · integración MCP verificada en [`MCP_INTEGRATION.md`](experiments/agent/docs/MCP_INTEGRATION.md) · etiqueta humana en [`results/exp_2/verdicts_manual.csv`](experiments/agent/results/exp_2/verdicts_manual.csv)

- **Resultado: el servicio sigue con el pipeline.**
- Las dos variantes usan `llama3.1:8b` y la misma recuperación (`/v1/retrieve`), sobre las 135 preguntas.
- El agente LangGraph no gana en las 64 comparativas nuevas, que es donde podía ganar: el pipeline acierta 5 que el agente no y el agente 2 que el pipeline no (McNemar exacto p=0.453).

  | | Agente | Pipeline |
  |---|---:|---:|
  | Aciertos (de 115 con respuesta) | 34 | 41 |
  | Tokens por pregunta | 1995 | 969 |
  | Latencia p50 | 2.4 s | 1.3 s |
  | Abstención correcta (de 20 sin respuesta) | 17 | 17 |

- El juez `qwen3:8b` coincide con la etiqueta humana en 197 de 270 veredictos (kappa 0.635).
- La primera corrida, con 34 preguntas (`exp_1`), queda como antecedente en el mismo README.

### N.º 6: memoria conversacional

[`experiments/conversation/docs/README.md`](experiments/conversation/docs/README.md) · resultados en [`results/`](experiments/conversation/results/)

- **Resultado: la memoria está adoptada en el servicio.**
- **Fase 1:** acumular el historial en la consulta empeora la búsqueda de las preguntas que se entienden solas.
- **Fase 2:** sobre 41 conversaciones de [`shared/eval/multiturn/`](shared/eval/multiturn/), en los 28 seguimientos que necesitan historial, `hybrid_rrf` acierta:
  - 17 con el seguimiento literal;
  - 21 con la pregunta reescrita por `llama3.2:3b` (2/6, p=0.289);
  - 25 con la pregunta autónoma (2/10, p=0.039).

  La reescritura no cambia ninguna de las 8 autocontenidas y cuesta 248 ms de p50 en GPU, pero no pasa dos de sus cuatro criterios de aceptación.
- **Fase 3:** un prompt `v2` con búsqueda doble (el seguimiento literal y la pregunta reescrita, fusionados con RRF) se eligió en `dev`. En `test` acierta 10 de 12, contra 11 del oráculo y 7 del literal (0/3, p=0.250).
- **Set v2 (115 conversaciones):**
  - En `dev` recupera 24 de 28 seguimientos, contra 18 del literal (0/6, p=0.031) y 23 del oráculo, sin cambiar ninguna de las 23 autocontenidas.
  - En su corrida única en `test` recupera 17 de 25, contra 14 sin memoria (3/0, p=0.250) y 19 del oráculo. Pierde 1 de 19 autocontenidas y no cambia la abstención.
  - Pasa los criterios de v2, aunque la mejora no es significativa.

### N.º 7: abstención por score

[`experiments/abstention/docs/README.md`](experiments/abstention/docs/README.md) · resultados en [`results/abstencion_v1/summary.json`](experiments/abstention/results/abstencion_v1/summary.json)

- **Resultado: no se adopta;** `abstention.enabled` queda en `false`.
- El umbral se eligió en una mitad de las 135 preguntas y se aplicó a la otra.
- Ningún score (similitud del embedder, `bge-reranker-v2-m3` o `rrf_score`) evita una alucinación. `llama3.2:3b` ya se abstiene en 17 de las 20 preguntas sin respuesta, y las 3 restantes sacan scores tan altos como las preguntas con respuesta.
- El embedder (AUROC 0.581) bloquea 5 de 56 preguntas con respuesta en verificación. El cross-encoder separa mejor (AUROC 0.751), pero su umbral no atrapa ninguna.
- El LLM, en cambio, dice "No lo sé" en 33 de las 115 preguntas con respuesta.

### N.º 8 y N.º 9: enrutador y preguntas sobre el sistema

[`experiments/router/docs/README.md`](experiments/router/docs/README.md)

- **N.º 8:** el clasificador de rutas no cumplió su regla de adopción, así que ninguna de sus rutas se activa.
- **N.º 9:** tampoco se adopta un cambio para las preguntas sobre el propio sistema:
  - una excepción en el prompt hace que `llama3.2:3b` trate 94 de 130 preguntas de contenido como preguntas sobre el asistente;
  - el clasificador reentrenado con preguntas reales no desvía ninguna de las 130, pero acierta solo 48 de 96 en las otras rutas.

El detalle del enrutador está en [Enrutador de preguntas](#enrutador-de-preguntas).

## Servicio `app/`

`docker compose -f docker-compose-prod.yml up` levanta Qdrant, TEI, Ollama con GPU (`llama3.2:3b`), un indexador y la API en el puerto 1013.

**Requisito:** una GPU NVIDIA con el driver y el [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) instalados. Sin ellos, Docker no crea el contenedor `ollama` (`could not select device driver "nvidia"`) y la API no arranca. Se comprueba con:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

### Endpoints

| Endpoint | Para qué |
|---|---|
| `POST /v1/query` | Pregunta y respuesta con fuentes citadas |
| `POST /v1/query/events` | Lo mismo, con los pasos en vivo por SSE |
| `POST /v1/retrieve` | Solo la recuperación, sin LLM |
| `POST /v1/feedback` | Valoración de una respuesta |
| `GET`, `PATCH`, `DELETE` `/v1/sessions` | Chats guardados del cliente |
| `GET /health`, `GET /ready` | Estado del servicio |

Los endpoints de [Explorar documentos](#explorar-documentos-y-preguntas-clave) tienen su propia sección.

### Corpus e indexado incremental

- El corpus servido es [`corpus_demo/`](corpus_demo/): los cinco documentos de `music-tagger`, el mismo corpus del set de preguntas.
- El indexador re-indexa de forma incremental. Si la configuración del índice (`chunk_size`, `chunk_overlap`, `embedding_model`, `embedding_revision`) no cambió:
  - solo embebe los chunks nuevos o editados (el ID es un hash del texto y sus tablas);
  - actualiza la posición de los que se movieron;
  - borra los que desaparecieron.
- Si la configuración cambió, reconstruye en `<alias>__<hash de la configuración>`, mueve el alias y conserva la colección anterior para volver atrás.

### Memoria conversacional

- `POST /v1/query` acepta un `history` opcional con los turnos anteriores (`question`, `answer`).
- Con historial, `llama3.2:3b` reescribe la pregunta, se buscan la literal y la reescrita, y se fusionan con RRF (experimento N.º 6). La pregunta reescrita vuelve en `rewritten_question`.
- Sin historial no se reescribe.

### Sesiones e historial guardado

- Con `QUERY_LOG_ENABLED`, cada `/v1/query`, también las fallidas, queda en `consultas`, y sus chunks en `consulta_chunks`.
  - Se guardan la pregunta, la pregunta reescrita y la respuesta completas, sin plazo de borrado.
  - Un cliente puede agrupar los turnos con `session_id`.
  - Si Postgres no responde, la API contesta igual y deja un aviso.
- Con `HISTORY_ENABLED` además del registro, un pedido con `session_id` y el encabezado `X-Client-Id` (un UUID por navegador) usa como historial los 2 últimos turnos guardados de esa sesión, en lugar del `history` del cuerpo.
  - La sesión guarda su dueño y un título: la primera pregunta, hasta 60 caracteres.
  - Una sesión de otro cliente responde 404.
  - Si la lectura falla, o si falta `X-Client-Id`, se usa el `history` del cuerpo.
  - Cada fuente citada guarda su texto y sus tablas.
  - `docker-compose-prod.yml` activa `HISTORY_ENABLED`.
- Con el mismo encabezado:
  - `GET /v1/sessions` lista los chats del cliente (`id`, `titulo`, `creada_en`, `actualizada_en`, `turnos`). Admite `limit` de 1 a 50 (20 por defecto) y `before` para pedir los anteriores a una fecha.
  - `GET /v1/sessions/{id}` devuelve un chat con sus turnos y las fuentes guardadas.
  - `PATCH` cambia el título (1 a 80 caracteres).
  - `DELETE` lo marca como borrado: deja de aparecer, pero sus consultas siguen en la base y en las vistas.
  - Un chat ajeno o borrado responde 404, y sin historial activo, 503.
- **Edición del último turno:** solo la última pregunta de un chat guardado se puede editar. Se reenvía con `reemplaza_consulta_id` (el `consulta_id` de ese turno): la consulta nueva toma el mismo número de turno, y la anterior deja de aparecer y de usarse como contexto, aunque sigue en la base. Editar cualquier otro turno, o un chat sin historial guardado, responde 409.

### Pasos en vivo (SSE)

`POST /v1/query/events` recibe lo mismo que `/v1/query` y responde con eventos SSE (`text/event-stream`):

- `meta`, con el `consulta_id`;
- un `paso` al empezar y al terminar cada etapa: lectura, reescritura, búsqueda (con los fragmentos y los 3 documentos con mejor puntaje), reranking, abstención, envío al LLM, verificación y guardado. Las etapas desactivadas llegan como `omitido`;
- al final, `resultado` (con el mismo JSON de `/v1/query`) o `error`.

Si el cliente corta la conexión antes del LLM, no se llama al modelo, y la consulta queda con estado 499, fuera del contexto y del historial. Detrás de Mangum, en la Lambda, los eventos llegan todos juntos al final.

### Feedback y CORS

- Cada respuesta de `/v1/query` trae su `consulta_id`. `POST /v1/feedback` guarda una valoración de esa consulta en `feedback` y responde 204: `valor` 1 o -1, y un `comentario` opcional de hasta 2 000 caracteres. Sin registro activo responde 503.
- Para un frontend en otro dominio, `CORS_ORIGINS` (una lista JSON, por ejemplo `["https://mi-front.example"]`) habilita CORS solo para esos orígenes, con los encabezados `X-API-Key` y `X-Client-Id`. Vacío, no hay CORS.

### Proveedor del modelo

- **`ollama`:** el servicio local, con `llama3.2:3b`.
- **`bedrock`:** la API Converse, probada con respuestas simuladas.
- **`none`:** la configuración de la nube. `/v1/query` responde 503 y `/v1/retrieve` funciona.

## Operación

`docker-compose-prod.yml` corre el servicio completo en local, con logs JSON, registro de cada consulta en Postgres, API keys, trazas en Phoenix y un canario diario en n8n.

- **Logs:** una línea JSON por request y un evento `query` con las latencias por etapa, los tokens y los chunks, sin el texto de la pregunta.
- **API keys:** con `REQUIRE_API_KEY`, `/v1/query` y `/v1/retrieve` exigen `X-API-Key`; `/health` y `/ready` quedan libres.
  - La base guarda solo el hash de cada clave.
  - Sin clave, o con una revocada, la respuesta es 401, y al pasar el límite por minuto, 429.
  - Las claves se crean, revocan y listan con `python -m app.manage_keys`.
  - El servidor MCP y el agente leen la suya del `.env` (`SCRIBE_API_KEY`, `AGENT_SCRIBE_API_KEY`).
- **Trazas:** con `OTEL_EXPORTER_OTLP_ENDPOINT`, cada consulta es un árbol de spans con atributos OpenInference: reescritura, búsqueda densa, BM25, fusión y LLM con tokens. Sin la variable, no se emite nada.
- **Canario:** n8n consulta cada día a las 13:00 UTC cinco preguntas fijas, con su propia clave, y guarda el resultado en `canario_ejecuciones`. Se probó con la API sana y con fallas provocadas: la API apagada, Qdrant apagado y el límite de latencia bajado.
- **Gate de evaluación:** reproduce el `recall@10` de 0.659 del pipeline servido sobre las 135 preguntas, tanto en local como en GitHub, y esa corrida es la línea base. Con 135 preguntas solo bloquea caídas grandes: usar solo búsqueda densa (0.637) o solo BM25 (0.615) no llega a ser significativo.

## Despliegue en AWS

La infraestructura está descrita en Terraform en [`infra/`](infra/), y el paso a paso del despliegue en [`infra/README.md`](infra/README.md). Nada se crea a mano en la consola: `terraform apply` crea la API pública en `us-east-2`, y `terraform destroy` la borra entera.

### Qué corre en la nube

- **Imagen:** [`app/Dockerfile.lambda`](app/Dockerfile.lambda), sobre la imagen base de Lambda para Python 3.12. El handler es [`app/lambda_handler.py`](app/lambda_handler.py), con FastAPI detrás de Mangum.
- **Embeddings:** el mismo `paraphrase-multilingual-MiniLM-L12-v2`, fijado por revisión y cuantizado en int8 (`onnx/model_quint8_avx2.onnx`), dentro de la imagen y servido con ONNX Runtime (`TEXT_EMBEDDER_MODE=onnx`).
- **Configuración:** [`app/config/pipeline-cloud.yaml`](app/config/pipeline-cloud.yaml). Usa el mismo chunking `293/25%` y `hybrid_rrf` top-10 que el servicio local, con `provider: none`: `/v1/retrieve` funciona y `/v1/query` responde 503.
- **Vectores:** el corpus está en Qdrant Cloud, con 400 chunks. Con el modelo int8, `recall@10` da 0.667 frente a 0.659 de la línea base (1 pregunta perdida y 2 ganadas, McNemar p = 1.0), con 111 ms por pregunta medidos desde fuera de AWS.
- **Secretos:** la Lambda lee de SSM al arrancar la URL y la clave de Qdrant (`/scribe-lab/qdrant_url`, `/scribe-lab/qdrant_api_key`). Los valores se cargan con la CLI, para que no queden en el estado de Terraform.
- **API keys:** `REQUIRE_API_KEY=true` y `API_KEY_STORE=ssm`. Las claves se validan contra los hashes guardados en `/scribe-lab/api_keys`, y se crean desde la PC con `KEY_STORE=ssm KEY_ACTION=create python -m app.manage_keys`. La clave queda en `.env` sin mostrarse.
- **Registro:** `QUERY_LOG_ENABLED=false`, porque la nube no usa Postgres. La rama `servicio` de las migraciones no tiene claves foráneas ni JSONB, para que también corra en Aurora DSQL.

### Recursos de Terraform

| Archivo | Recurso | Para qué |
|---|---|---|
| [`ecr.tf`](infra/ecr.tf) | Repositorio `scribe-lab-api` | Guarda la imagen de la Lambda, con tags inmutables, escaneo al subir y solo las 5 imágenes más recientes |
| [`logs.tf`](infra/logs.tf) | Grupo `/aws/lambda/scribe-lab-api` | Logs JSON de la API, guardados 7 días |
| [`iam.tf`](infra/iam.tf) | Rol `scribe-lab-api-lambda` | Solo escribe logs y lee los parámetros `/scribe-lab/*` de SSM |
| [`lambda.tf`](infra/lambda.tf) | Lambda, alias `live` y su URL pública | La API, con 2048 MB, 60 s de tiempo máximo y concurrencia reservada de 5 |
| [`alerts.tf`](infra/alerts.tf) | Presupuestos de USD 1 y USD 10, tema SNS y dos alarmas | Avisos por correo si hay gasto, errores o solicitudes rechazadas por el límite de concurrencia |

- **Freno contra abuso de la URL pública:** la concurrencia reservada, de como máximo 5 instancias a la vez. Los presupuestos solo avisan; no cortan el gasto. Además, excluyen créditos y reembolsos, así que avisan por el uso real aunque lo cubra el crédito de la cuenta.
- **Lo que queda fuera de Terraform, a propósito:**
  - los valores de los secretos en SSM, para que no queden en el estado;
  - Qdrant Cloud, porque no es AWS;
  - el usuario de CI, creado por el dueño de la cuenta con [`ci-policy.json`](infra/ci-policy.json);
  - NAT Gateway, balanceador, API Gateway y Secrets Manager, porque cobran desde el primer día y no hacen falta.
- **Imagen y configuración:** Terraform ignora el cambio de imagen, para no deshacer lo que sube `cd.yml`. Si cambia la configuración de la Lambda, como la memoria o las variables, `terraform apply` publica una versión nueva.

### Entrega continua (`cd.yml`)

[`.github/workflows/cd.yml`](.github/workflows/cd.yml) corre con cada tag `v*`, si la variable del repositorio `CD_ENABLED` vale `true`, con la clave del usuario de CI guardada en los secretos de GitHub. Dos despliegues nunca corren a la vez.

1. Construye la imagen y la escanea con Trivy. Una vulnerabilidad crítica con arreglo disponible frena el despliegue.
2. Sube la imagen a ECR, publica una versión nueva de la Lambda y la invoca directamente. Si `/health` no responde 200, el alias `live` no se mueve.
3. Mueve `live` a la versión nueva y prueba la URL pública: `/health` debe dar 200, y `/v1/retrieve` sin clave debe dar 401. Si algo falla, `live` vuelve a la versión anterior.

También se puede volver a una versión anterior a mano: *Actions → cd → Run workflow*, con el número de versión en `rollback_to`.

### Del cambio a producción

1. Un cambio entra por pull request hacia `main`.
2. El CI corre lint, `lint-imports`, los tests unitarios y los de integración. Si el cambio toca el retrieval, la etiqueta `eval` activa el gate de evaluación sobre las 135 preguntas.
3. Con `main` en verde, un tag `v*` dispara `cd.yml`, que publica la versión nueva en la Lambda con su prueba de humo y su vuelta atrás.
4. El servicio local se actualiza con `docker compose -f docker-compose-prod.yml up -d --build`. El indexador re-indexa de forma incremental, y la migración `servicio@head` se aplica sola.
5. [`qdrant-keepalive.yml`](.github/workflows/qdrant-keepalive.yml) consulta cada lunes el clúster de Qdrant Cloud para mantenerlo activo.

### Arranque en frío

- La primera invocación tras subir una imagen nueva tarda unos 45 s, porque AWS descarga la imagen y el arranque pasa el límite de 10 s. `cd.yml` invoca la versión nueva antes de mover `live`, así que esa espera no la sufre quien usa la URL.
- Con la imagen en caché, una instancia nueva responde en unos 6.7 s, y una caliente en 30 ms dentro de AWS (0.4 s medidos desde fuera).
- Por eso el tiempo máximo es de 60 s, y el modelo se carga en la primera consulta en vez de en el arranque.

### Verificación desde internet

Con `v0.1.0` y luego `v0.1.1`: `/health` responde 200, `/v1/retrieve` con clave 200, sin clave o con una clave inválida 401, y `/v1/query` 503.

## Explorar documentos y preguntas clave

### Documentos, resúmenes y temas

| Endpoint | Devuelve |
|---|---|
| `GET /v1/documentos` | Palabras, chunks, chunks usados, recuperaciones, temas, descripción y los primeros 2200 caracteres para la vista previa |
| `GET /v1/documentos/{nombre}` | El documento con su Markdown |
| `GET /v1/documentos/{nombre}/fragmentos` | Todos los chunks en orden, con sus tablas y recuperaciones |
| `GET /v1/resumenes` | Todos los resúmenes, con su documento y sus tres primeros puntos |
| `GET /v1/documentos/{nombre}/resumenes` | El revisado de `resumenes/revisados/<doc>.md`, los extra de `resumenes/revisados/<doc>/<id>.md` y los del usuario |
| `GET /v1/temas` | Los temas del corpus |

### Lo que administra cada usuario (con `X-Client-Id`)

- **Carpetas:** `GET` y `POST /v1/carpetas`, `PATCH` y `DELETE /v1/carpetas/{id}`, `PUT` y `DELETE /v1/carpetas/{id}/documentos/{nombre}`. Los nombres son únicos sin importar mayúsculas, hasta 100 carpetas.
- **Vocabulario:** `GET`, `POST`, `PATCH` y `DELETE /v1/vocabulario`, con término, concepto y estado `agregado` u `oculto`, hasta 500 términos. Ajusta los temas del usuario.
- **Documentos propios:** `POST /v1/documentos` con `nombre` y `markdown`, hasta 2 MB y 50 por usuario. `DELETE /v1/documentos/{nombre}` solo borra los propios.
- **Resúmenes:** `POST /v1/documentos/{nombre}/resumenes`, `PATCH` y `DELETE /v1/resumenes/{id}`, hasta 20 por documento, sobre cualquier documento.

### Aislamiento entre usuarios

- El Markdown queda en Postgres, y sus chunks en la colección de Qdrant `documentos_usuarios`, separada del corpus para que la reindexación no los borre. Cada chunk lleva el campo `propietario` (`cliente_id` más API key).
- `/v1/query`, `/v1/query/events` y `/v1/retrieve` buscan en el corpus más los documentos del dueño del `X-Client-Id`. Los documentos de otros usuarios nunca entran, ni en la búsqueda densa ni en BM25.
- La migración `s0018_explorar` crea las tablas de carpetas, documentos y resúmenes del usuario, vocabulario y preguntas clave, con el rol `app_explorar`. Lo que guarda el usuario vive en Postgres y Qdrant, nunca en el repositorio.

### Preguntas clave

- `GET /v1/preguntas-clave` devuelve al instante la ventana guardada de hasta 10 preguntas clave. Si el ranking de semillas cambió, la actualiza en segundo plano con un candado (`actualizando`).
- `GET /v1/preguntas-clave/{id}` trae sus fragmentos con texto, tablas y recuperaciones.
- **Cómo se arman:**
  - Una semilla es un chunk del corpus con más de 3 recuperaciones.
  - Su grupo suma hasta 3 chunks recuperados con ella en 2 o más preguntas, vecinos (±2) o similares (≥ 0.75), de hasta 3 documentos.
  - `llama3.2:3b` escribe una pregunta en español por grupo.
- **Cuándo se publica una pregunta:** solo si está en español, si la búsqueda devuelve la semilla en el top 5 y al menos la mitad del grupo en el top 10, y si no repite otra pregunta (similitud ≥ 0.9).
- **Cómo se actualizan:**
  - Solo las semillas nuevas llaman al LLM, hasta 10 por actualización.
  - Las semillas que salen se archivan, y las que vuelven se reactivan.
  - Una semilla fallida se reintenta cuando duplica sus recuperaciones.
- **Variantes por usuario:** con `X-Client-Id`, cada usuario ve la primera variante de cada pregunta que todavía no usó.
  - Una pregunta cuenta como usada si llega en `pregunta_clave_id` de `/v1/query` o `/v1/query/events`, o si lo que el usuario escribió se parece a una sugerida (similitud ≥ 0.9).
  - Al usarla, se genera en segundo plano la siguiente variante, que no puede parecerse (≥ 0.85) a lo que ese usuario ya preguntó. Mientras tanto, la ventana responde `reformulando`.
  - Con 5 variantes usadas, el lugar lo ocupa la siguiente pregunta archivada.
- `POST /v1/documentos/{nombre}/preguntas` genera, en una llamada, una pregunta para cada uno de 3 tramos del documento (del corpus o propio). Aplica las mismas validaciones, no guarda las preguntas y admite hasta 5 pedidos por hora por usuario.
- **Qué cuenta como recuperación:**
  - la consulta fue a `corpus`, no se abstuvo, es de los últimos 30 días y menciona al menos un término del vocabulario del corpus;
  - cada pregunta distinta cuenta una vez;
  - los chunks de menos de 40 letras o números no cuentan.
- **Vocabulario del corpus:** sale de los chunks ([`shared/vocabulary.py`](shared/vocabulary.py)). Incluye siglas, identificadores entre comillas invertidas, nombres de varias palabras y palabras poco comunes repetidas.
- **Piloto** ([`experiments/key-questions/results/pilot.json`](experiments/key-questions/results/pilot.json)):
  - 3 semillas: el validador acepta una pregunta real en las 3 y rechaza las 6 erróneas;
  - de 3 preguntas generadas (3 llamadas), pasó 1; las otras 2 no devolvieron la semilla en el top 5;
  - con los datos al cierre había 210 filas de consultas válidas, 76 chunks contados y 3 con más de 3 recuperaciones.

## Enrutador de preguntas

El enrutador corre en modo sombra, con `router.enabled` en [`app/config/pipeline.yaml`](app/config/pipeline.yaml).

- **Saludos, agradecimientos y despedidas:** se reconocen con una regla de frases cerradas y reciben un mensaje fijo con la lista de documentos, sin búsqueda ni LLM.
- **Las demás preguntas:** pasan por una regresión logística sobre el mismo vector de la búsqueda ([`app/config/router.npz`](app/config/router.npz)), que sugiere una de 9 rutas.
  - Ninguna ruta del clasificador está activa (`active_routes: []`), porque el experimento N.º 8 no cumplió su regla de adopción.
  - Todo lo que no es un saludo se responde con los documentos.
- **Registro:** cada consulta guarda en `consultas` la ruta usada, la sugerida, su confianza y su origen (`regla` o `clasificador`, migración `s0015_rutas`).
- **Respuestas:** `/v1/query` y el detalle de sesión devuelven la ruta, y `/v1/query/events` emite un paso `enrutador`.

## Capas anti-alucinación

Las capas están en [`shared/eval/grounding.py`](shared/eval/grounding.py):

- LettuceDetect por oración;
- NLI (mDeBERTa) por oración × chunk;
- chequeo de cifras contra el contexto;
- abstención por score de recuperación.

**Resultado contra la etiqueta humana:**

- La combinación encuentra 14 de 17 oraciones problemáticas, con precisión 0.30.
- Tarda 15.9 s por pregunta en CPU con el NLI en el host (p50); el contenedor `nli` es varias veces más rápido.
- La abstención se mide con el score guardado junto a cada chunk (`base_chunks.csv`). Las preguntas sin respuesta y con respuesta se solapan, así que no se adopta un umbral, y el experimento N.º 7 lo confirma con las 135 preguntas.
- En el servicio las capas quedan desactivadas (`grounding.enabled: false`, `abstention.enabled: false`).

Los resultados y tiempos están en el README del experimento N.º 4.

## Base de evaluación en Postgres

Postgres se levanta y migra con:

```bash
docker compose -f docker-compose-dev.yml up -d postgres
alembic upgrade heads
```

Esto crea `documentos`, `chunks`, `preguntas` y `pregunta_documentos`.

- [`experiments/sql/load_eval.py`](experiments/sql/load_eval.py) carga:
  - el corpus servido: 5 documentos y 400 chunks, con los mismos IDs que Qdrant;
  - las 135 preguntas;
  - el benchmark del agente: 2 corridas, 270 respuestas y 540 veredictos (juez y humano), con las mismas cifras que el README del experimento N.º 5.
- Seis vistas de análisis ([`migrations/views/`](migrations/views/)) calculan sobre esas tablas, entre otras cosas, las tasas por tipo de pregunta y el κ de Cohen entre el juez y la etiqueta humana.
- Los experimentos 1 a 4 viven en CSV y MLflow.
- El detalle está en [`experiments/sql/docs/README.md`](experiments/sql/docs/README.md).

## Matemática usada en el proyecto

La recuperación está en [`shared/retrieval.py`](shared/retrieval.py), las métricas en [`shared/eval/metrics.py`](shared/eval/metrics.py) y la verificación de respuestas en [`shared/eval/grounding.py`](shared/eval/grounding.py) y [`detector/`](detector/). Cada técnica indica qué pregunta responde.

### Recuperación (qué chunks recibe el LLM)

- **Similitud coseno** (Qdrant, `Distance.COSINE` en [`shared/ingest.py`](shared/ingest.py)): ¿qué tan cerca en significado están la pregunta y un chunk? Mide el ángulo entre sus vectores de embeddings, sin importar su largo. Solo compara vectores del mismo modelo de embeddings.
- **BM25 / Okapi BM25** (`BM25Index`): ¿qué chunks comparten las palabras exactas de la pregunta?
  - El término `log(1 + (n - freq + 0.5) / (freq + 0.5))` es el **IDF (Inverse Document Frequency)**: pesa más los términos raros del corpus.
  - `k1 = 1.5` satura la repetición de un término, y `b = 0.75` penaliza los chunks largos.
- **RRF / Reciprocal Rank Fusion** (`reciprocal_rank_fusion`): ¿cómo combinar dos rankings cuyos scores no son comparables (coseno contra BM25)? Suma `1/(k+rank+1)` por lista, usando solo la posición (ver [`experiments/hybrid-search/docs/README.md`](experiments/hybrid-search/docs/README.md)).
- **Reranking con cross-encoder** (`rerank`): a diferencia de dense y BM25, que puntúan la pregunta y el chunk por separado, el cross-encoder procesa el par `(pregunta, chunk)` junto en un solo forward pass y devuelve un score de relevancia.
  - Es más caro por candidato y más preciso para reordenar un pool reducido.
  - `ms-marco` devuelve un **logit** (sin acotar, solo sirve para ordenar), no una probabilidad.
  - El pipeline servido no lo usa (experimento N.º 3).

### Verificación de respuestas (qué oraciones no tienen sustento)

- **NLI, clasificación de pares** ([`detector/nli_app.py`](detector/nli_app.py), `nli_scores`): ¿el chunk (premisa) respalda la oración (hipótesis), la contradice o no dice nada sobre ella? mDeBERTa clasifica cada par en `entailment`, `neutral` o `contradiction`. Por oración se toman la mayor implicación y la mayor contradicción entre los 10 chunks.
- **Softmax** (`logits.softmax(-1)`): convierte los tres puntajes crudos del NLI en probabilidades que suman 1 entre clases excluyentes.
- **Clasificación por token** (LettuceDetect, `sentence_scores`): ¿qué tramo de la respuesta parece inventado? El modelo da una probabilidad por token con su rango de caracteres, y la oración toma la probabilidad más alta de sus tokens.

### Evaluación (qué tan bien funciona cada pieza)

- **Coincidencia difusa de cadenas** (`rapidfuzz.fuzz.partial_ratio_alignment`): ¿el gold span aparece en el chunk aunque difieran espacios, saltos de línea o cortes? Pide similitud de Levenshtein ≥ 0.8 y cobertura del span ≥ 0.9 ([`EVAL_METHODOLOGY.md`](shared/eval/EVAL_METHODOLOGY.md)).
- **Recall@k / MRR@k:** métricas estándar de IR. Recall indica si el chunk correcto aparece entre los primeros k resultados, y MRR en qué posición (es el recíproco del rank).
- **Precisión y recall de un detector** (fase 2 del experimento N.º 4): de las oraciones que marca, ¿cuántas tenían problema? Y de las que tenían problema, ¿cuántas marca? Se calculan contra la etiqueta humana por oración.
- **AUROC** (fase 2 del experimento N.º 4): ¿qué tan bien ordena un score los positivos por encima de los negativos, sin elegir umbral? Es la proporción de pares (positivo, negativo) bien ordenados: 0.5 es azar y 1.0 es separación perfecta.
- **Intervalo de Wilson** (`wilson_ci`): ¿entre qué valores está una proporción medida en pocas preguntas? A diferencia del intervalo normal, no se sale de [0, 1] ni se anula cuando hay 0 o n aciertos. Acota las abstenciones falsas del agente en el experimento N.º 5.
- **Bootstrap CI** (`bootstrap_ci`): remuestrea con reemplazo (1000 veces) los aciertos por pregunta para estimar un intervalo de confianza del 95 %, sin asumir una distribución normal.
- **McNemar exacto** (en los `ANALYSIS.md` de hybrid-search y reranking): ¿la diferencia entre dos métodos sobre las mismas preguntas es real o azar? Solo cuentan las preguntas donde los métodos discrepan, y su reparto se contrasta con una binomial al 50 %. Su potencia, calculada sumando la binomial sobre los pares discordantes, fijó las 64 comparativas nuevas del experimento N.º 5.
- **Regla de decisión fijada de antemano** (`get_best_run` en [`shared/tracking.py`](shared/tracking.py)): `recall@10` con desempate por `mrr@10`. Se escribió antes de ver los resultados, para no elegir la métrica que favorece al método preferido.

## Calidad, tests y CI

```bash
pip install -r requirements.txt
pre-commit install   # activa `ruff check` antes de cada commit y los tests unitarios antes de cada push (los ganchos son locales, no se versionan)
pytest tests/unit --cov=shared --cov-report=term-missing
docker compose -f docker-compose-dev.yml up -d postgres
alembic upgrade heads   # crea las tablas de las dos ramas (evaluacion y servicio) en el Postgres local
pytest tests/integration
```

- **Lint:** las reglas de `ruff` están en [`ruff.toml`](ruff.toml). [`.importlinter`](.importlinter) impide que el código de producción importe el de laboratorio.
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): en cada push corre `ruff check .`, `lint-imports` y los tests unitarios con cobertura. Falla si [`shared/eval/metrics.py`](shared/eval/metrics.py) o [`shared/retrieval.py`](shared/retrieval.py) bajan de 80 %.
- **Tests unitarios:** no usan red ni modelos. El embedder, el LLM y el cross-encoder se reemplazan por dobles, y Qdrant se reemplaza por dobles o corre en memoria (`QdrantClient(":memory:")`, en los tests de indexado).
- **Gancho de pre-push** ([`.pre-commit-config.yaml`](.pre-commit-config.yaml)): corre lo mismo que el CI salvo `ruff`, que ya se verifica al hacer commit: `pytest tests/unit` con cobertura y el mínimo de 80 %.
  - Si algo falla, el push se cancela antes de subir nada.
  - Usa el `python` del `PATH`, así que el push se hace con el entorno virtual activado. Sin él, el gancho falla y el push también se cancela.
- **Tests de integración** ([`tests/integration`](tests/integration/)): crean una base descartable en Postgres, aplican las migraciones y prueban la API, el indexado, la búsqueda y el servidor MCP contra un Qdrant real, con el embedder y el LLM simulados.
  - Se saltean si Postgres o Qdrant no están levantados.
  - En GitHub corren en el job `integration` de `ci.yml`, con Postgres 17 y Qdrant `v1.19.1` como contenedores, en los PR hacia `main` y a mano (`workflow_dispatch`).
- **Gate de evaluación** ([`.github/workflows/eval.yml`](.github/workflows/eval.yml)): corre en los PR con la etiqueta `eval`, o a mano.
  - Indexa `corpus_demo/` con TEI en CPU y calcula el acierto por pregunta en el top 10 de las 135 preguntas.
  - Bloquea si se pierden más preguntas de las que se ganan frente a [`shared/eval/gate_baseline.csv`](shared/eval/gate_baseline.csv), con McNemar exacto p < 0.05.

## Stack y versiones fijadas

| Servicio | Para qué | Dónde |
|---|---|---|
| **Qdrant** | Vector store para la búsqueda densa | `docker-compose-dev.yml`, puerto `6333` |
| **Text Embeddings Inference** (HuggingFace) | Sirve `paraphrase-multilingual-MiniLM-L12-v2` por HTTP | `docker-compose-dev.yml`, puerto `1010` |
| **Ollama** | LLM de generación y de juez | `docker-compose-dev.yml`, puerto `1014` |
| **LettuceDetect** ([`detector/`](detector/)) | Servicio FastAPI propio con `KRLabsOrg/lettucedect-210m-eurobert-es-v1`, detecta alucinación por span | `docker-compose-dev.yml`, puerto `1011`, perfil `eval` |
| **NLI** ([`detector/nli_app.py`](detector/nli_app.py)) | Servicio FastAPI propio con `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, misma imagen que LettuceDetect | `docker-compose-dev.yml`, puerto `1012`, perfil `nli` |
| **MLflow** | Tracking de cada corrida de cada experimento | `docker-compose-dev.yml`, puerto `5000` |
| **Postgres 17** | Resultados de evaluación (`pgvector/pgvector:0.8.1-pg17`) y consultas del servicio (`postgres:17`, sin puerto publicado) | Puerto `1015` en dev |
| **Arize Phoenix** (`version-21.0.0`) | Recibe las trazas OpenTelemetry de la API | `docker-compose-prod.yml`, `127.0.0.1:1016` |
| **n8n** (`2.45.7`) | Canario diario contra `/v1/query` | `docker-compose-prod.yml`, `127.0.0.1:1017`, flujo en [`n8n/canario.json`](n8n/canario.json) |

Todos los servicios corren con `docker compose up` y se reutilizan entre experimentos. El esquema de Postgres se versiona con Alembic ([`migrations/`](migrations/)) y se accede con SQLAlchemy ([`shared/db.py`](shared/db.py)).

**Versiones fijadas:**

- Qdrant `v1.19.1` en `docker-compose-dev.yml`, que es la versión con la que se generaron todos los resultados, y `qdrant-client>=1.19,<1.20`.
- El juez LLM configurado en [`shared/settings.py`](shared/settings.py) es `qwen3:8b`. DeepSeek queda solo en los scripts que reproducen `exp_5` y `exp_6`.

## Estructura del repositorio

- [`app/`](app/): servicio FastAPI.
  - API: `main.py`, `api/v1.py`, `schemas.py`, `deps.py`.
  - Operación: logs JSON (`log.py`), API keys (`auth.py`) y su script (`manage_keys.py`), registro de consultas (`query_log.py`) y trazas (`telemetry.py`).
  - Indexador incremental detrás del alias de Qdrant (`reindex.py`).
  - `config/pipeline.yaml` y un `Dockerfile` sin root.
- [`corpus_demo/`](corpus_demo/): corpus versionado que indexa el servicio.
- [`shared/`](shared/): código común.
  - Ingesta y chunking; retrieval (dense, BM25, RRF, rerank); pipeline del servicio (`pipeline.py`).
  - Clientes LLM (Ollama y Bedrock, más un modo sin modelo) y spans OpenTelemetry (`tracing.py`).
  - Prompts, tracking y settings.
  - El set de evaluación y el gate ([`shared/eval`](shared/eval/)).
- [`experiments/chunking/`](experiments/chunking/): experimento N.º 1, barrido de `chunk_size`/`overlap`, con tablas markdown separadas del embedding.
- [`experiments/hybrid-search/`](experiments/hybrid-search/): experimento N.º 2, dense contra BM25 contra fusión híbrida (RRF).
- [`experiments/reranking/`](experiments/reranking/): experimento N.º 3, cross-encoder sobre el mejor retriever de la etapa anterior.
- [`experiments/evaluation/`](experiments/evaluation/): experimento N.º 4, evaluación de respuestas (jueces LLM en la fase 1, verificación por oración contra etiquetas humanas en `generative/`).
- [`experiments/agent/`](experiments/agent/): experimento N.º 5, agente con tool calling contra el pipeline fijo, con el mismo modelo y la misma recuperación.
- [`experiments/conversation/`](experiments/conversation/): experimento N.º 6, memoria conversacional, con el seguimiento literal, el historial concatenado y la pregunta reescrita por un LLM.
- [`experiments/abstention/`](experiments/abstention/): experimento N.º 7, abstención por score de recuperación (embedder, cross-encoder y RRF) contra la abstención del propio LLM.
- [`experiments/sql/`](experiments/sql/): carga idempotente en Postgres del corpus servido, del set de preguntas y del benchmark del agente (`load_eval.py`).
- [`agent/`](agent/): agente LangGraph (`python -m agent "pregunta"`).
  - Usa `qwen3:8b` con `buscar_documentos` del servidor MCP y `no_hay_respuesta` local.
  - Tiene un límite de pasos y tokens, y registra cada llamada con su latencia.
- [`mcp_server/`](mcp_server/): servidor MCP por stdio (`python -m mcp_server.server`) con `buscar_documentos` (`/v1/retrieve`) y `preguntar` (`/v1/query`). Se registra en Claude Code con `claude mcp add`.
- [`migrations/`](migrations/): migraciones de Alembic en dos ramas, en modo autocommit y con una sentencia DDL por migración.
  - La rama `evaluacion` crea `documentos`, `chunks`, `preguntas`, `pregunta_documentos`, `corridas_eval`, `resultados_pregunta`, `veredictos`, `conversaciones_eval`, `turnos_eval` y seis vistas de análisis.
  - La rama `servicio` crea `api_keys`, `sesiones`, `consultas`, `consulta_chunks`, `feedback`, `canario_ejecuciones`, el rol `app_writer` y cinco vistas de operación. No usa claves foráneas ni JSONB, para que también corra en Aurora DSQL.
  - `docker-compose-prod.yml` aplica solo la rama `servicio` (`alembic upgrade servicio@head`).
- [`n8n/`](n8n/): flujo del canario diario (`canario.json`) y el script que lo importa con sus credenciales (`importar.sh`).
- [`detector/`](detector/): imagen de los servicios LettuceDetect (`detector_app.py`) y NLI (`nli_app.py`), con FastAPI, versiones fijas y arranque offline.
- [`tests/`](tests/):
  - `unit/`: métricas, BM25/RRF, ingesta, parseo del juez, capas de grounding, carga de respuestas y chunks, pipeline, API, cliente LLM, indexado incremental, servidor MCP y agente. Los corre el CI.
  - `data/`: verifica que los gold spans sean literales en el corpus, que cada tipo de pregunta tenga los gold spans que le corresponden, y que los veredictos cargados en Postgres y el κ de su vista coincidan con el archivo de etiquetas. Corre solo en local.
  - `integration/`: migraciones, restricciones, carga y vistas contra Postgres, y el flujo API → Qdrant → Postgres con API key. Corre en local y en el job `integration` del CI.
- [`infra/`](infra/): Terraform de AWS (ECR, logs, IAM, Lambda con alias `live` y URL pública, presupuestos y alarmas), con su paso a paso en `README.md`.
- [`.github/workflows/`](.github/workflows/): `ci.yml` (lint, unitarios e integración), `eval.yml` (gate de evaluación), `cd.yml` (entrega continua a la Lambda) y `qdrant-keepalive.yml`.
- [`docs/evidencia/`](docs/evidencia/): capturas de la interfaz, mostradas en [`EVIDENCIA.md`](EVIDENCIA.md).
