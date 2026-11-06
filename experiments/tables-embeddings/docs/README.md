# Experimento N.º 16 — Elegir la tabla por embeddings

**Estado vigente: no se adopta; se detuvo en la medición sin generación (0 llamadas al LLM).** <mark>La tabla correcta queda entre las 3 más parecidas en 12 de los 13 pedidos que tienen tabla, y el código no detecta que T14 no tiene ninguna: 11/14, y la regla pedía ≥ 13/14.</mark> La regla se fijó antes de correr; si se cumplía, seguían el margen de duda, el piloto y la corrida con corte.

| Medida | Resultado |
| --- | --- |
| Tabla correcta en el top 3 | 12/13 con tabla; fuera: T05 y T06 |
| Tabla correcta primera | 8/13 |
| Sin tabla detectado por código (T14) | no: al menos un registro comparte palabras con el pedido |
| Total contra la regla | 11/14 < 13 |
| Llamadas al LLM | 0 |

Datos por pedido (top 3 con su similitud, margen entre la 1.ª y la 2.ª, registros que cubren el pedido y entidades detectadas) en [summary.json](../results/seleccion_embeddings_v1/summary.json). Corrida del 2026-11-06 en el experimento MLflow `rag-system-eval-tables-embeddings`.

## Qué se usa

| Pieza | Valor | Dónde |
| --- | --- | --- |
| Registros | Los 20 de tablas v2 (17 tablas Markdown y 3 listas) | [music-tagger.json](../../../corpus_demo/tablas/music-tagger.json) |
| Descripción | Documento, sección, columnas y las 3 primeras filas | `describe()` en [tables.py](../../../shared/tables.py) |
| Vectores | El embedder de producción, `paraphrase-multilingual-MiniLM-L12-v2` por TEI, normalizados; similitud coseno | `ranked_by_similarity()` en [tables.py](../../../shared/tables.py) |
| Sin tabla | Un registro cubre el pedido si comparte al menos una palabra (sin las de relleno como «tabla» o «lista») con su sección, columnas o filas | `covers()` en [tables.py](../../../shared/tables.py) |
| Filas ausentes | Entidades del pedido (palabras con mayúscula o mixtas) que no están en el registro ni en su documento | `entities()`, `missing_entities()` en [tables.py](../../../shared/tables.py) |

## Dónde estamos

- **T05** («Lista en una tabla las clases del dataset y cuántas canciones tiene cada una») no trae ninguna de las dos tablas con `n` por categoría al top 3; gana la de kernels. **T06** («Tabla de los enfoques históricos y su accuracy») tiene la tabla de genesis fuera del top 3, con similitudes muy juntas (0.341, 0.335, 0.321).
- **La regla de cobertura por palabras no sirve para T14:** con 20 registros siempre aparece alguno que comparte una palabra del pedido, así que el código no llegaría a decir «No hay una tabla con …».
- **Las entidades sí se detectan:** en T13, XGBoost como fila ausente; en T14, Nova Micro y Nova Lite. No se llegó a usarlas porque la corrida se detuvo antes.
- **El margen de duda no se calibró,** porque la medición previa no pasó. En 3 pedidos la diferencia entre la 1.ª y la 2.ª es menor que 0.05 (T05 0.047, T06 0.006, T07 0.0015).

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d embedder mlflow-server
python experiments/tables-embeddings/run.py
```

Escribe `results/<EXP>/summary.json` y registra una corrida en MLflow; no llama al LLM. Si el `summary.json` ya existe, se detiene.
