# Experimento N.º 15 — Tablas armadas por código desde registros estructurados (tablas v2)

**Estado vigente: no se adopta.** <mark>Con las listas de viñetas como registros, el techo llega a 85/86, pero el LLM se equivoca al elegir la tabla y, sin tabla, no nombra las filas ausentes: las dos corridas se cortaron en el piloto, con 8 y 10 llamadas al LLM.</mark> La regla, fijada antes de correr, es la de E5: ≥ 90 % de celdas correctas (78 de 86), 0 inventadas y «no encontrado» en las 3 celdas ausentes de T13 y T14. En ninguna corrida se mostró una celda inventada. `llama3.2:3b`, temperatura 0, semilla 42, una corrida por variante:

| Variante | Paso en que se detuvo | Llamadas al LLM | Resultado |
| --- | --- | --- | --- |
| Solo tablas Markdown (17 registros) | Techo sin LLM: 75/86 < 78; T08 y T09 son listas | 0 | no |
| Tablas y listas de viñetas (20 registros) | Corte en el piloto, en T13: 9 errores > 8 permitidos | 8 | no |
| Ajuste: preselección por código de 5 tablas | Corte en el piloto, en T14: «no encontrado» imposible | 10 | no |

| Paso del protocolo, con listas | Resultado |
| --- | --- |
| Evaluador con las tablas esperadas / con una respuesta errónea | 86/86 / 0/86 |
| Techo con la selección correcta | 85/86: solo falta `MIN_SCORE` en T08, que está en otra lista de 2 viñetas |
| Piloto sin ajuste (T01, T05, T07, T13) | T01 0/6, T05 5/5, T07 5/5, T13 0/3 |
| Piloto con preselección (T01, T05, T07, T13, T14) | T01 6/6, T05 0/5, T07 5/5, T13 3/3, T14 0/2 |

Datos en los `summary*.json` de [tablas_v2](../results/tablas_v2/) y [tablas_v2_listas](../results/tablas_v2_listas/), con las tablas elegidas y cada celda en sus CSV. Corridas del 2026-11-06 en el experimento MLflow `rag-system-eval-tables-v2`.

## Qué se usa

| Pieza | Valor | Dónde |
| --- | --- | --- |
| Registros | Al indexar, cada tabla Markdown se convierte en documento, sección, encabezados, filas y la línea original de cada fila: 17 tablas en los 5 documentos | `table_records()` en [tables.py](../../../shared/tables.py), [music-tagger.json](../../../corpus_demo/tablas/music-tagger.json) |
| Selección | El LLM devuelve en JSON solo la tabla (lista cerrada de ids, o «ninguna») y después las columnas y filas (listas cerradas de esa tabla), más las filas y columnas que el pedido nombra y no están. No escribe valores | `select_table()`, `select_parts()` en [tables.py](../../../shared/tables.py) |
| Armado | El código toma cada valor del registro, cita la línea de la fila y verifica la celda con el verificador de E5 contra los fragmentos indexados del documento; lo ausente sale como «no encontrado» | `assemble()` en [tables.py](../../../shared/tables.py) |
| Evaluación | La de E5; las columnas se emparejan por los valores que coinciden y, a igualdad, por el nombre | `evaluate()` en [run.py](../run.py) |
| Protocolo de costo | Validar el evaluador sin LLM, calcular el techo con la selección correcta, piloto de 5, corrida única con corte | `validate()`, `run_llm()` en [run.py](../run.py) |

## Dónde estamos

- **Las listas de viñetas suman 3 registros, todos del README del motor de descarga:** las 5 tablas de la base de datos, las 5 variables de `app/config/settings.py` y los 4 scripts standalone. La regla es general (3 o más viñetas seguidas con la forma `` `clave` (detalle) — descripción `` bajo un mismo encabezado); el modelo pasa a elegir entre 20 tablas en vez de 17. `MIN_SCORE` y `candidates_max` quedan fuera porque forman una lista aparte de 2 viñetas.
- **Sin ajuste, el error es de elección de tabla:** para T01 el LLM eligió la tabla de warm-up («Corrida (con HPSS…)») en vez de la de workers, y para T13 la de recall y precisión por categoría en vez de la de ablación. Todo lo mostrado era real, de otra tabla.
- **El ajuste**, elegido con T01 y T13, que son de entrenamiento, preselecciona por código las 5 tablas cuyo catálogo comparte más palabras con el pedido. Arregla T01 (6/6) y T13 (3/3, con XGBoost como «no encontrado»), pero T05 se queda sin ninguna tabla que sirva entre las 5 (techo 80/86) y en T14, sin tabla, el LLM devuelve el pedido entero como columna ausente y ninguna fila ausente, así que Nova Micro y Nova Lite no aparecen.
- **Con la selección correcta, el código arma bien las tablas:** 85 de 85 celdas alcanzables, con la línea de origen verificada en los fragmentos indexados. Lo que falla es la elección del LLM de 3B.
- **Falta repetir con Nova Micro,** que es quien elige.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d qdrant embedder ollama mlflow-server
python experiments/tables-v2/run.py
```

`EXP` elige el set de registros (`tablas_v2_listas` con las listas) y `ADJUSTMENT` la variante (`preseleccion_5`). Lee [music-tagger.json](../../../corpus_demo/tablas/music-tagger.json) y los fragmentos de `exp_paired_293_73`. Valida el evaluador y calcula el techo sin LLM; solo si el techo alcanza la regla corre el piloto y después el resto con corte, una vez. Escribe `results/<EXP>/summary.json` con las llamadas al LLM y el paso en que se detuvo. Si el `summary.json` ya existe, se detiene.
