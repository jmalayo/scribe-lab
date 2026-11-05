# Experimento N.º 9 — Preguntas sobre el propio sistema y saludos mixtos

**Estado vigente: no se adopta ninguna opción; el servicio queda como estaba.** <mark>Ni el ajuste de prompt (C) ni el clasificador reentrenado (A) cumplen su regla, y la segunda oportunidad tras la abstención (B) no se corrió porque el «No lo sé» del LLM es texto libre.</mark> La regla de saludos, que es lo único activo, no capturó ninguna de las 9 preguntas mixtas («hola, ¿qué es HPSS?») y sí los 34 saludos del set. Las reglas se fijaron antes de correr. Modelo de respuesta `llama3.2:3b` con temperatura 0 y semilla 42, juez `qwen3:8b`:

| Opción | Criterio | Resultado | ¿Cumple? |
| --- | --- | --- | --- |
| C. Prompt con excepción para preguntas sobre el asistente | 0 regresiones en corpus de prueba | 53 de 130 | no |
| | ≥ 90 % de preguntas meta con la descripción | 14/15 | sí |
| | 0 respuestas de corpus reemplazadas por la descripción | 94 de 130 | no |
| B. Plantilla después de la abstención | — | no corrida por dependencia | — |
| A. Regresión logística reentrenada, antes de la búsqueda | 0 preguntas de corpus desviadas (cota 3/130 = 2.3 %) | 0 de 130 | sí |
| | ≥ 90 % de acierto en las otras rutas, con umbral | 48/96 | no |

Las dos corridas de cada prompt dieron respuestas idénticas, así que no hubo ruido que descontar. Datos en [summary_prueba.json](../results/preguntas_sistema_v1/summary_prueba.json), con cada error y su respuesta. Corridas del 2026-11-06 en el experimento MLflow `rag-system-eval-system-questions`, una por opción.

## Qué se usa

| Pieza | Valor | Dónde |
| --- | --- | --- |
| Preguntas meta de prueba | Las 14 `meta_capacidad` de prueba del set del enrutador (12 normales y 2 difíciles) y «Hola, ¿en qué puedes ayudarme?» | `MIXED_META` en [run.py](../run.py) |
| Corpus de prueba | 130: 36 de [preguntas_corpus_realistas.csv](../../../shared/eval/router/preguntas_corpus_realistas.csv) (`split_sugerido` = `test`), las 26 `corpus` de prueba del set del enrutador y las 68 de las 135 que caen en prueba | `load_sets()` en [run.py](../run.py) |
| División de las 135 | Por grupo = documento y sección (hasta `###`) del primer `gold_span`, grupos enteros a cada lado con semilla 42: 67 de entrenamiento y 68 de prueba. Cada pregunta sin respuesta es su propio grupo. Unir todas las secciones citadas de forma transitiva junta 86 preguntas en un solo grupo, por eso se usa el primer `gold_span` | [division_135_por_grupo.csv](../../../shared/eval/router/division_135_por_grupo.csv) |
| Correcta (135) | Veredicto `correcta` del juez contra `expected_answer`; en las sin respuesta, veredicto `abstencion` | `add_correctness()` en [run.py](../run.py) |
| Correcta (sin referencia) | El set realista y el del enrutador no tienen respuesta de referencia: cuenta como correcta si no es «No lo sé» ni la descripción del sistema | `add_correctness()` en [run.py](../run.py) |
| Regresión | Correcta en las dos corridas del prompt actual e incorrecta en las dos del nuevo | `option_c()` en [run.py](../run.py) |
| Ajuste de C | Una sola corrección de la redacción, mirando solo entrenamiento (22 meta y 35 de corpus realista) | `summary_ajuste_redaccion1.json` y `summary_ajuste_redaccion2.json` en [results](../results/preguntas_sistema_v1/) |
| Opción A | Entrenamiento: 176 de otras rutas del set del enrutador, 35 del set realista y las 67 de las 135 (278, 102 de `corpus`). `C=100` y umbral calibrado con validación cruzada sobre entrenamiento, igual que el experimento N.º 8 | `option_a()` en [run.py](../run.py) |

## Dónde estamos

- **C, primera redacción** (pedir que copie la descripción exacta): en entrenamiento, 0 de 22 preguntas meta recibieron la descripción. `llama3.2:3b` sigue la regla del «No lo sé» o parafrasea, y nunca copia el texto.
- **C, segunda y última redacción** (responder solo `ASISTENTE`, que el código cambia por la descripción con la lista de documentos): acierta el meta, 14 de 15 en prueba; solo falla RD-24, «¿Cómo puedo preguntarte sobre un documento específico?», que sigue en «No lo sé». Pero el modelo escribe `ASISTENTE` en 94 de las 130 preguntas de corpus: en 52 sola y en 42 delante de una respuesta. Las correctas caen de 63/130 a 12/130. De las 53 regresiones, 47 son respuestas reemplazadas por la descripción, 5 pasan a «No lo sé» y 1 (`q092`) baja a parcial. Gana 2 (`q118` y `q123`, sin respuesta): pasan de una respuesta inventada a la descripción, que el juez cuenta como abstención, así que no son una mejora de contenido.
- **El costo de C sería bajo:** 988 tokens de entrada p50 contra 907. La latencia del LLM baja de 520 a 271 ms p50, pero solo porque la mayoría de las respuestas se reducen a una palabra.
- **B no se corrió.** Necesita leer por código que el modelo se abstuvo, y hoy la abstención solo se detecta buscando «no lo sé» en el texto (`abstained()`). Queda para cuando la política de respuestas tenga una salida estructurada.
- **A no desvía ninguna pregunta de corpus, pero porque casi no enruta.** Su umbral calibrado es 0.95: con él acierta 48 de 96 en las otras rutas, y `reformatear_mostrar` y `resumen_documento` casi nunca se eligen (recall 0.154 y 0.231). Sin umbral acierta 83/96, pero desvía 16 de 130. Sumar preguntas reales de contenido al entrenamiento (102 de `corpus` contra 22 del experimento N.º 8) corrige los desvíos, pero no da margen para separar las otras rutas con esta regla.
- **Los sets de corpus nuevos se escribieron mirando el corpus**, igual que las 135. Las consultas reales que guarda el modo sombra (ruta sugerida y confianza en `consultas`) son la mejor fuente para un siguiente intento, etiquetadas a mano.
- **Falta repetir con Nova Micro:** C depende del modelo de respuesta; A no, porque solo usa el embedder.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d qdrant embedder ollama mlflow-server
python experiments/system-questions/run.py
```

Necesita la colección `exp_paired_293_73`, `llama3.2:3b` y `qwen3:8b` en Ollama. Con `PHASE = "ajuste"` corre el prompt candidato una vez sobre entrenamiento (`REDACCION` elige el nombre de los archivos). Con `PHASE = "prueba"` corre el prompt actual y el candidato dos veces cada uno sobre las 145 preguntas de prueba, guarda cada bloque en `answers_prueba_<prompt>_<corrida>.csv` para poder retomar, juzga las 68 de las 135, entrena la opción A y registra dos corridas en MLflow. Si el `summary` ya existe, se detiene; para otra corrida se cambia `EXP`. Las respuestas en CSV se versionan en la carpeta de resultados.
