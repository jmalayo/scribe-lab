# Experimento N.º 14 — Historial en el generador y fuentes reutilizadas en los seguimientos (E4)

**Estado vigente: no se adopta; `memory.answer_history` y `memory.reuse_sources` quedan apagados.** <mark>Pasar los dos últimos turnos al generador y sumar 5 fragmentos del turno anterior gana en las conversaciones nuevas (0 → 5 de 35), pero pierde 13 de las 115 actuales que hoy aciertan.</mark> La regla, fijada antes de correr, pedía no perder ninguna y ganar en las nuevas. `llama3.2:3b` con el prompt `v1`, memoria `multi_consulta`, temperatura 0 y semilla 42, juez `qwen3:8b`, dos corridas por condición con resultados idénticos:

| | Base (servicio actual) | Candidata | Regla |
| --- | --- | --- | --- |
| Actuales (`multiturno_v2`), aciertan | 39/115 | 35/115 | — |
| …que la base acierta y la candidata no | — | 13 | 0 |
| …que la candidata acierta y la base no | — | 9 | — |
| Nuevas (`multiturno_forma_v1`), aciertan | 0/35 | 5/35 | candidata > base |
| ¿Cumple? | — | no (pierde 13) | — |
| Tokens de entrada / latencia del LLM p50 | 922 / 341 ms | 1 537 / 581 ms | — |

Por tipo nuevo, base → candidata: reformatear 0 → 1 de 7, mostrar literal 0 → 1, estado 0 → 2, continuar 0 → 0 y elípticos 0 → 1. Datos en [summary.json](../results/seguimientos_forma_v1/summary.json) y las respuestas juzgadas en [answers_juzgadas.csv](../results/seguimientos_forma_v1/answers_juzgadas.csv). Corrida del 2026-11-06 en el experimento MLflow `rag-system-eval-conversation-form`.

## Qué se usa

| Pieza | Valor | Dónde |
| --- | --- | --- |
| Base | El servicio: `multi_consulta` (literal + reescritura `v2`, fusionadas con RRF) y el generador con el prompt `v1` sin historial | [pipeline.yaml](../../../app/config/pipeline.yaml) |
| Candidata | Lo mismo, más `answer_history`: los dos últimos turnos van al prompt antes del contexto, y `reuse_sources: 5`: se suman hasta 5 fragmentos que recuperó el turno anterior y que no estén ya | `MemoryConfig` y `add_previous_sources()` en [pipeline.py](../../../shared/pipeline.py), `with_history()` en [prompts.py](../../../shared/prompts.py) |
| Actuales | Las 115 conversaciones de `multiturno_v2`, historial en modo oráculo | [multiturno_v2.jsonl](../../../shared/eval/multiturn/multiturno_v2.jsonl) |
| Nuevas | 35, 7 por tipo: reformatear (tabla, viñetas, una oración), mostrar la tabla literal, estado de la conversación, continuar y elípticos. Cada una parte de preguntas del set de 135 y reusa su respuesta | [multiturno_forma_v1.jsonl](../../../shared/eval/multiturn/multiturno_forma_v1.jsonl) |
| Acierta | Juez `correcta` contra la respuesta esperada (`abstencion` o `correcta` en las sin respuesta). Reformatear además exige el formato pedido; mostrar literal exige que estén todas las celdas de la tabla del documento | `grade()` en [run.py](../run.py) |
| Regla | Por corrida: ninguna actual acertada por la base deja de acertar con la candidata, y la candidata acierta más nuevas que la base | `decide()` en [run.py](../run.py) |

## Dónde estamos

- **Las 13 pérdidas:** `a04`, `a10`, `a15`, `a20`, `c18`, `c25`, `c26`, `c29`, `c31`, `n08`, `n09`, `n20` y `n42`. Solo `a04` es un vaivén del juez sobre un texto casi igual (similitud 0.94, de `correcta` a `parcial`). En las demás la respuesta cambia: `a10`, `c29` y `n20` pasan a «No lo sé», y `c31` y `n42`, sin respuesta en el corpus, pasan de abstenerse a responder. Sin `a04` siguen siendo 12.
- **Las 9 ganancias** (`a09`, `a12`, `c06`, `c11`, `c24`, `c36`, `n03`, `n12`, `n43`) son sobre todo «No lo sé» que pasan a respuesta correcta.
- **Ni la base ni la candidata arman tablas ni viñetas:** el prompt `v1` pide 2-3 oraciones, así que «Ponlo en una tabla» se responde con prosa. `F01` con la candidata repite el dato correcto, pero sin tabla. «Muéstrame la tabla tal cual» devuelve una paráfrasis, no la tabla del documento; el plan prevé que eso lo resuelva la ruta `reformatear_mostrar`, que sigue en modo sombra.
- **Estado de la conversación:** con la base, «¿En dónde nos quedamos?» se busca en los documentos y termina en «No lo sé»; con la candidata acierta 2 de 7, y en el resto mezcla la conversación con lo recuperado.
- **38 de las 115 actuales** dan exactamente la misma respuesta en las dos condiciones.
- **Falta repetir con Nova Micro,** porque las pérdidas vienen del generador.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d qdrant embedder ollama mlflow-server
python experiments/conversation-form/run.py
```

Necesita la colección `exp_paired_293_73`, `llama3.2:3b` y `qwen3:8b`. Guarda cada bloque en `answers_<condición>_<corrida>.csv` para poder retomar, juzga las respuestas distintas, escribe `results/<EXP>/summary.json` y registra una corrida en MLflow. Si el `summary.json` ya existe, se detiene.
