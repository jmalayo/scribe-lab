# Experimento N.º 13 — Estadísticas del corpus, resúmenes por documento y tablas (E5)

**Estado vigente: se adopta la parte de estadísticas; resúmenes y tablas no.** <mark>Las cifras de las estadísticas las calcula un script fijo y las inserta una plantilla: 0 números sin respaldo en las dos corridas. Con `llama3.2:3b`, los resúmenes inventan afirmaciones y las tablas no llegan a una sola celda correcta, aun con el ajuste permitido.</mark> Las tres partes sirven a rutas del enrutador, que sigue en modo sombra ([experimento N.º 8](../../router/docs/README.md)), así que ninguna llega todavía al servicio. `llama3.2:3b` con temperatura 0 y semilla 42, juez `qwen3:8b`, dos corridas por parte y variante:

| Parte | Regla, fijada antes de correr | Corrida 1 | Corrida 2 | ¿Cumple? |
| --- | --- | --- | --- | --- |
| Estadísticas (53 preguntas), con la corrección de integración | 100 % de los números del texto salen del script; con 0 resultados, «0 con estos términos: [lista]» | 0 de 325 números sin respaldo; 9/9 con 0 bien | igual | **sí** |
| Estadísticas con el documento detectado por código (una corrida, 53 llamadas) | 0 números sin respaldo y documento correcto en 53/53 | 0 de 253 números sin respaldo; documento 53/53; parámetros 53/53 | — | **sí** |
| Resúmenes (5 documentos, 44 puntos) | Cobertura ≥ 70 % en cada documento y 0 afirmaciones que no estén en el documento | 30/44; README del motor 2/10; 11 afirmaciones falsas | 24/44; 12 falsas | no |
| Resúmenes con el ajuste (por sección) | La misma | 35/44; README del motor 5/10; ≥ 15 falsas | 36/44; README 6/10; ≥ 16 falsas | no |
| Tablas (14 pedidos, 86 celdas) | ≥ 90 % de celdas correctas con valor y cita verificados por código, 0 inventadas, «no encontrado» en las ausentes de T13 y T14 | 0/86; 0 inventadas; 0/3 «no encontrado» | igual | no |
| Tablas con el ajuste (cita obligatoria) | La misma | 0/86; 0 inventadas; 0/3 | igual | no |

Datos en los `summary_<parte>[_<ajuste>].json` de [results](../results/rutas_corpus_v1/), con los CSV de cada respuesta, punto, afirmación y celda. Corridas del 2026-11-06 en el experimento MLflow `rag-system-eval-corpus-routes`, una por parte y variante.

## Qué se usa

| Pieza | Valor | Dónde |
| --- | --- | --- |
| Estadísticas | Script fijo sobre los 5 documentos y los 400 fragmentos: menciones, documentos que lo mencionan, documento que más lo menciona, tamaño y términos distintivos (TF-IDF al indexar). El LLM solo extrae `operacion`, `termino` y `documento` de listas cerradas (esquema JSON); la plantilla dice qué se buscó y declara que cuenta menciones | [corpus_stats.py](../../../shared/corpus_stats.py) |
| Glosario | 35 términos con sus variantes, 7 de ellos ausentes del corpus (XGBoost, Whisper, Nova Micro, SVM, PostgreSQL, Redis, CNN) | `GLOSSARY` en [corpus_stats.py](../../../shared/corpus_stats.py) |
| Preguntas de estadística | 53, con los parámetros esperados; 4 piden términos fuera del glosario | [preguntas_estadistica.csv](../../../shared/eval/stats/preguntas_estadistica.csv) |
| Verdad por otro camino | `grep -o -i -w` sobre los archivos para las menciones y `count` de Qdrant por documento para los fragmentos | `stats_truth()` en [run.py](../run.py) |
| Resúmenes | Prompt `v1` adaptado: «usando ÚNICAMENTE su texto», 6 a 10 viñetas con el documento completo (`num_ctx` 16384). Ajuste: una o dos viñetas por sección `##` | [summaries.py](../../../shared/summaries.py) |
| Evaluación de resúmenes | Lista de 44 puntos; el juez decide si cada punto está cubierto. Cada afirmación se juzga contra los 6 fragmentos del mismo documento que mejor puntúa BM25, más un chequeo de números. Todas las marcadas se revisaron a mano | [puntos_clave_resumenes.md](../../../shared/eval/summaries/puntos_clave_resumenes.md), `run_summaries()` en [run.py](../run.py) |
| Tablas | El LLM propone columnas y filas (máx. 8 × 5) con el contexto del pedido; se busca por fila (`hybrid_rrf` top-10); el LLM devuelve `valor`, `fuente` y `cita` por celda; el código exige cita literal, números del valor dentro de la cita y la fila nombrada en la cita, y dibuja la tabla escapando `\|`. Ajuste: cita obligatoria si hay valor | [tables.py](../../../shared/tables.py) |
| Evaluación de tablas | Las 14 tablas de [tablas_esperadas.md](../../../shared/eval/tables/tablas_esperadas.md). Celda correcta = verificada y con los números (o la mayoría de las palabras) del valor esperado; inventada = mostrada con un valor que no está en su documento | `evaluate_table()` en [run.py](../run.py) |
| Ajuste permitido | Uno por parte, mirando solo los errores de entrenamiento: `tagger-music-genesis.md` y el README del motor para los resúmenes; T01, T03, T05, T07, T09, T11 y T13 para las tablas. La regla se evalúa siempre sobre todo el set | `SUMMARY_TRAIN_DOCS`, `TABLE_TRAIN_IDS` en [run.py](../run.py) |

## Dónde estamos

- **Estadísticas: el script coincide con `grep` en las 53 preguntas** y las dos corridas dan textos idénticos. La primera corrida tuvo dos fallos de integración que se corrigieron antes de seguir: la redacción del LLM para los términos de un documento pasó el chequeo numérico pero decía «una fase de 30» (30 eran menciones), y los 4 términos fuera del glosario se contaron como otro (Kubernetes → «kernel», TensorFlow → HPSS, mood → MERT, Bach → «balanced accuracy»). Ahora los términos de un documento salen siempre de la plantilla, y el término y el documento extraídos solo se aceptan si aparecen en la pregunta; si no, se pregunta. En la primera corrida también faltaba el total en los datos de «documento que más menciona» y el chequeo lo detectó.
- **Con el documento detectado por código, los parámetros salen bien en 53/53.** El código busca el nombre del archivo o un alias (`genesis`, `benchmark`, «plan few-shot», «motor de descarga»…) antes de llamar al LLM, que solo elige operación y término. Antes de llamar al LLM se validó el evaluador: documento 53/53 por código, 53/53 respuestas esperadas sin números sin respaldo y 53/53 respuestas con un número agregado detectadas. Datos en `summary_estadisticas_documento_por_codigo.json`.
- **Parámetros de estadística, con el documento elegido por el LLM: 47/53 bien en las dos corridas.** Las 6 restantes (`ST41`, `ST43`, `ST44`, `ST45`, `ST46`, `ST48`) piden un documento concreto y el LLM devuelve `todos`; la respuesta trae el dato de ese documento junto con los demás. El CSV de respuestas de la primera corrida se sobrescribió con el de la corrección; de la primera queda su `summary_estadisticas.json`.
- **Resúmenes: las afirmaciones falsas son el problema principal.** Ejemplos: «la eliminación de HPSS mejoró la precisión del Random Forest» (bajó 3.6 puntos), «baja-contemplativa tiene silhouette negativo» (0.0221), «la Fase 1 obtiene 48.9 %» (no se ejecutó), siglas inventadas como «HPSS (High-Pass Filter Short-Time)», y por sección, «se reprodujo el 73.9 %» o «kernel_size=15 se rechazó» (nunca se validó). Las dos corridas no dan el mismo texto, aun con temperatura 0. La revisión manual está en `resumenes_afirmaciones_revision_manual.csv` y `resumenes_afirmaciones_por_seccion_revision_manual.csv`.
- **El juez de afirmaciones marca todas las falsas, pero también muchas verdaderas:** en la primera variante, 23 de 23 falsas y 28 falsas alarmas de 89 verdaderas. Sin revisión manual, la regla de 0 afirmaciones no se puede decidir solo con el juez.
- **Tablas: el esquema ya falla.** El LLM copia los encabezados de la tabla que tenga en el contexto, no los del pedido: T13 (árbol, Random Forest y XGBoost) sale como «Fase del plan / Estado», T07 como la tabla de silhouette y T14 como «Tiempo real de producción». En las celdas, el LLM a veces da el valor correcto sin cita (214.8, 2.24) y a veces inventa (7384 s para 16 workers). La verificación rechaza todo eso: ninguna celda inventada llega a la tabla, pero tampoco ninguna correcta. Con la cita obligatoria, de 189 celdas solo 4 pasan la verificación.
- **Falta repetir con Nova Micro,** que puede cambiar resúmenes y tablas; las estadísticas no dependen del modelo salvo en la extracción de parámetros.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d qdrant embedder ollama mlflow-server
python experiments/corpus-routes/run.py
```

`PART` elige la parte (`estadisticas`, `estadisticas_documento_por_codigo`, `resumenes` o `tablas`) y `ADJUSTMENT` la variante (`correccion_integracion`, `por_seccion`, `cita_obligatoria`). Necesita la colección `exp_paired_293_73`, `llama3.2:3b` y `qwen3:8b`. Escribe `results/<EXP>/summary_<parte>[_<ajuste>].json` y sus CSV, y registra una corrida en MLflow. Si ese `summary` ya existe, se detiene.
