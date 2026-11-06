# Experimento N.º 17 — Elegir la tabla con BM25 + embeddings (RRF) y opciones para el usuario

**Estado vigente: no se adopta.** <mark>La elección por código pasa su regla (13/14, con T14 detectado como «sin tabla»), pero la corrida completa se cortó en T10 con 12 celdas mal, más de las 8 que permite el 90 %; 11 llamadas al LLM.</mark> No hubo celdas inventadas, los «no encontrado» de T13 y T14 salieron 3/3 y las filas ausentes se nombraron (XGBoost; Nova Micro y Nova Lite). Reglas fijadas antes de correr: la tabla correcta entre las opciones mostradas en ≥ 13/14 y T14 «sin tabla»; después, ≥ 90 % de celdas correctas, 0 inventadas, 3/3 «no encontrado» y filas ausentes nombradas.

| Paso | Resultado | Llamadas al LLM |
| --- | --- | --- |
| Medición sin LLM | Tabla correcta entre las opciones en 13/14 (falla T05); T14 «sin tabla»; margen calibrado con entrenamiento 0.00053; se preguntaría al usuario en 8/14 | 0 |
| Validación del evaluador | 86/86 con las tablas esperadas, 0/86 con una respuesta errónea | 0 |
| Piloto (T01, T05, T07, T13, T14) | 16/21; T05 0/5 | 4 |
| Corrida con corte | Cortada en T10: 50/62 celdas, 12 mal > 8 | 11 en total |

Datos en [summary.json](../results/seleccion_hibrida_v1/summary.json) y las tablas armadas en [tablas_generadas.json](../results/seleccion_hibrida_v1/tablas_generadas.json). Corrida del 2026-11-06 en el experimento MLflow `rag-system-eval-tables-hybrid`.

## Qué se usa

| Pieza | Valor | Dónde |
| --- | --- | --- |
| Catálogo | Los 20 registros; texto de búsqueda: documento, sección, columnas y todas las filas | `search_text()` en [tables.py](../../../shared/tables.py) |
| Elección | BM25 y embeddings de producción fusionados con RRF (k = 60) | `hybrid_ranking()` en [tables.py](../../../shared/tables.py) |
| Opciones | Si la diferencia de RRF entre la 1.ª y la 2.ª es menor que el margen, se muestran hasta 5 para que el usuario elija; en la corrida se simula que elige la correcta si está entre ellas. Margen: el menor que hace preguntar en todos los pedidos de entrenamiento con la 1.ª equivocada | `options_to_show()` en [tables.py](../../../shared/tables.py), `calibrate()` en [run.py](../run.py) |
| Sin tabla | Si todas las entidades del pedido (mayúsculas, nombres mixtos o con guion bajo) faltan en las candidatas: «No hay una tabla con esos datos en los documentos» y las más cercanas | `all_rows_missing()` en [tables.py](../../../shared/tables.py) |
| LLM | Solo elige columnas y filas de las listas cerradas de la tabla elegida; la tabla no la elige el LLM (congelado hasta Nova Micro) y las filas ausentes las pone el código | `build()` en [run.py](../run.py) |

## Dónde estamos

- **Los 12 errores:** T05 0/5 (la tabla con `n` por categoría no está entre las 5 opciones), T10 5 (el LLM no eligió la columna `n`), T06 1 (no eligió la fila «**Random Forest**») y T08 1 (`MIN_SCORE` está en una lista aparte de 2 viñetas). 6 son de la elección del LLM y 6 del catálogo o la búsqueda.
- **El margen calibrado es muy chico** y aun así haría preguntar en 8 de 14 pedidos: la fusión deja a la 1.ª y la 2.ª casi empatadas con frecuencia.
- **Lo que sí funciona por código:** detectar T14 sin tabla, nombrar XGBoost, Nova Micro y Nova Lite como filas ausentes, y armar sin inventar.
- **Pendiente con Nova Micro:** la elección de columnas y filas, que es la parte que todavía hace el LLM.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d qdrant embedder ollama mlflow-server
python experiments/tables-hybrid/run.py
```

Si el `summary.json` ya existe, se detiene.
