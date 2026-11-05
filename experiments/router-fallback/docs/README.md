# Experimento N.º 10 — Segunda oportunidad después del «No lo sé»

**Estado vigente: cumple su regla, pero no se activa.** <mark>Solo funciona sobre el prompt `v2`, que da el `estado` estructurado, y el experimento N.º 11 no adoptó `v2`.</mark> Con `prompt_version: v1` no hay un `no_se` que el código pueda leer. Cuando una respuesta `v2` termina en `no_se`, el clasificador decide: si la ruta de mayor probabilidad es `meta_capacidad` o `fuera_de_alcance`, la respuesta pasa a ser su mensaje fijo; con cualquier otra ruta se mantiene el «No lo sé». Las reglas se fijaron antes de correr y se cumplen igual en las dos corridas:

| Regla | Resultado | ¿Cumple? |
| --- | --- | --- |
| Como máximo 2 de las 42 sin respuesta redirigidas a una plantilla | 0 de 42 (19 terminaron en `no_se`) | sí |
| ≥ 90 % de las meta y fuera de alcance de prueba que terminaron en `no_se`, redirigidas bien | 11 de 12 (91.7 %) | sí |
| Las 135 con respuestas idénticas con y sin la segunda oportunidad | 0 de 135 cambian (5 terminaron en `no_se`, ninguna con ruta activa) | sí |

Datos en [summary.json](../results/segunda_oportunidad_v1/summary.json). Corrida del 2026-11-06 en el experimento MLflow `rag-system-eval-router-fallback`.

## Qué se usa

| Pieza | Valor | Dónde |
| --- | --- | --- |
| Respuestas | Las de `v2` del experimento N.º 11, las dos corridas. No se genera nada nuevo: la segunda oportunidad solo mira el `estado` y la pregunta | `ANSWERS` en [run.py](../run.py) |
| Clasificador | La regresión logística del experimento N.º 9 (opción A), con los mismos 278 ejemplos y `C=100`, sin umbral | `train_classifier()` en [run.py](../run.py), `router_reentrenado.npz` en [results](../results/segunda_oportunidad_v1/) |
| Las 42 sin respuesta | Las 18 de `preguntas_sin_respuesta.jsonl` y las 24 de `shared/eval/unanswerable/`. Las otras 2 sin respuesta de las 135 (`q005`, `q032`) se informan aparte | `evaluate()` en [run.py](../run.py) |
| Meta y fuera de alcance | 15 meta de prueba (las 14 del set del enrutador y «Hola, ¿en qué puedes ayudarme?») y las 12 `fuera_de_alcance` de prueba | `load_sets()` del experimento N.º 11 |
| Redirigida bien | La ruta ganadora es la de su grupo: `meta_capacidad` para las meta y `fuera_de_alcance` para las de fuera de alcance | `evaluate()` en [run.py](../run.py) |

## Dónde estamos

- **Resuelve las preguntas fuera de alcance, no las meta.** 11 de las 12 fuera de alcance terminan en `no_se`, y el clasificador manda 10 a su plantilla. Falla `R5-30` («¿Cómo hago un currículum?»), que va a `meta_capacidad` con 0.86. De las 15 meta, solo 1 termina en `no_se`: las otras 14 salen como `parcial` con texto que no responde, por ejemplo «Los documentos no definen qué hace este asistente, pero lo usan así: …». La segunda oportunidad no las toca.
- **Margen justo en la segunda regla:** con 12 casos, un fallo más (10 de 12, 83 %) la incumple.
- **No toca ninguna pregunta de contenido:** de las 5 de las 135 que terminan en `no_se` y de las 19 de las 42, ninguna tiene una ruta activa como ganadora. `q005` termina en `no_se` con ruta `corpus` y `q032` en `parcial`.
- **Para activarla** hace falta servir `v2` (o un prompt que dé el mismo `estado`) y que ese prompt pase su propia regla.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d embedder mlflow-server
python experiments/router-fallback/run.py
```

Necesita `answers_juzgadas.csv` del experimento N.º 11 en su carpeta de resultados. Reentrena el clasificador con el TEI del puerto 1010, escribe `results/<EXP>/summary.json` y `router_reentrenado.npz`, y registra una corrida en MLflow. Si el `summary.json` ya existe, se detiene. Las respuestas con su ruta (`answers_con_ruta.csv`) se versionan en la carpeta de resultados.
