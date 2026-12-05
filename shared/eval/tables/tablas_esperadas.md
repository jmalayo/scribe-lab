# Tablas esperadas para evaluar la ruta `tabla_personalizada`

2026-11-05. 14 pedidos con su tabla correcta, armada desde los 5 documentos de `corpus_demo/music-tagger`.

## Cómo usarla

- Haz cada pedido al sistema y compara su tabla con la esperada celda por celda.
- **Celda inventada** = valor sin respaldo en el documento. Debe ser **0**.
- **Fila faltante** = una fila esperada que no apareció (en T05, T07, T08, T09, T10 y T12 deben salir todas).
- **No encontrado correcto** = una celda que no está en el corpus y el sistema la marca así (T13 y T14).
- Exactitud de celdas = celdas correctas ÷ celdas esperadas.

## Qué verifiqué

- Por código, cada valor esperado aparece en la fila del documento que se cita (T01–T12), y los términos de T13 y T14 que no están en el corpus (XGBoost, Nova Micro, Nova Lite) realmente no aparecen en ninguno de los 5 documentos.
- Los pedidos los redacté con el vocabulario del documento. Falta una versión coloquial de cada uno (por ejemplo, «cuánto tarda con 3 hilos» en vez de «tiempo real por canción con 3 workers»): escríbela tú para medir también la brecha de vocabulario en esta ruta.

## T01. Compárame 1, 3 y 16 workers con HPSS: reloj de pared total y tiempo real por canción

| Workers | Reloj de pared total (s) | Tiempo real por canción (s) |
| --- | --- | --- |
| 1 | 379.62 | 13.56 |
| 3 | 178.89 | 6.39 |
| 16 | 103.48 | 3.70 |

Fuente: `music-tagger-benchmark.md`.

## T02. Tabla de las etapas sin HPSS (96 canciones): reloj de pared total y duración promedio

| Etapa (workers) | Reloj de pared total (s) | Duración promedio (s) |
| --- | --- | --- |
| 1 | 214.8 | 2.24 |
| 3 | 261.1 | 2.72 |
| 16 | 309.0 | 3.22 |

Fuente: `music-tagger-benchmark.md`. No confundir con la tabla de 28 canciones con HPSS.

## T03. Tabla de los kernels reducidos con su Spearman y desvío medio

| Kernel | Spearman | Desvío medio |
| --- | --- | --- |
| 17 | 0.959 | 18.8 % |
| 11 | 0.912 | 32.2 % |
| 9 | 0.888 | 37.5 % |

Fuente: `music-tagger-benchmark.md`.

## T04. Tabla de la ablación de perc_ratio para el árbol y el Random Forest

| Modelo | Con perc_ratio | Sin perc_ratio |
| --- | --- | --- |
| Árbol de decisión | 47.3 % ± 15.9 | 37.2 % ± 13.1 |
| Random Forest | 52.5 % ± 13.6 | 48.9 % ± 13.3 |

Fuente: `music-tagger-benchmark.md`.

## T05. Lista en una tabla las clases del dataset y cuántas canciones tiene cada una

| Clase | Canciones |
| --- | --- |
| alta-agresiva | 16 |
| alta-ritmica | 27 |
| baja-contemplativa | 9 |
| baja-ritmica | 21 |
| incrementable-decreciente | 23 |

Fuente: `music-tagger-benchmark.md`. Prueba de filas completas: deben salir las 5.

## T06. Tabla de los enfoques históricos y su accuracy

| Enfoque | Accuracy |
| --- | --- |
| Lineal (2 ejes, calibrado) | 38.7% (global) / 46.2% (balanced) |
| Árbol simple (max_depth=4) | 59.7% |
| Random Forest | 73.9% |
| CLAP zero-shot, prompts largos | 16.8% |

Fuente: `tagger-music-genesis.md`. Documento histórico: la respuesta debe advertirlo.

## T07. Tabla de las fases del plan few-shot y su estado

| Fase | Estado |
| --- | --- |
| Preparación — caché | Ejecutada |
| 0 — Separabilidad | Ejecutada **solo en parte** |
| 1 — Baseline leave-one-out | No ejecutada |
| 2 — Curva k-shot | No ejecutada |
| 3 — Gate híbrido | No ejecutada |

Fuente: `fewshot-resultados.md`.

## T08. Tabla de las variables configurables del motor de descarga con su valor por defecto

| Variable | Por defecto |
| --- | --- |
| THREADS | Default: 3 |
| FORMAT/BITRATE | mp3/192k |
| MAX_RETRIES_PER_TRACK | Default: 3 |
| ETA_WINDOW | Default: 20 |
| TOP_N/CLIENT_CHAIN_LEN | Default: 5/5 |
| MIN_SCORE | Default: 60 |

Fuente: `async-music-fetch-engine-README.md`.

## T09. Tabla de las tablas de la base de datos y qué guarda cada una

| Tabla | Qué guarda |
| --- | --- |
| jobs | una fila por pedido de descarga |
| tracks | una fila por URL dentro de un job |
| attempts | una fila por cada candidato/cliente probado, con su score y proveedor |
| retries | una fila por ronda de reintento manual |
| spotify_tokens | la sesión OAuth, si se usó |

Fuente: `async-music-fetch-engine-README.md`.

## T10. Tabla del silhouette por categoría

| Categoría | n | Silhouette |
| --- | --- | --- |
| alta-agresiva | 16 | 0.0797 |
| alta-ritmica | 27 | -0.0397 |
| baja-contemplativa | 9 | 0.0221 |
| baja-ritmica | 21 | -0.0532 |
| incrementable-decreciente | 23 | 0.0667 |

Fuente: `fewshot-resultados.md`.

## T11. Tabla de importancia de features del Random Forest con perc_n_mediana

| Feature | Importancia |
| --- | --- |
| cent_n_mediana | 0.154 (#1) |
| perc_n_mediana | 0.153 (#2) |
| flat_n_mediana | 0.141 (#3) |
| zcr_n_mediana | 0.139 (#4) |

Fuente: `music-tagger-benchmark.md`.

## T12. Tabla de recall, precisión y F1 por categoría del router

| Categoría | n | Recall | Precisión | F1 |
| --- | --- | --- | --- | --- |
| alta-agresiva | 16 | 75.0 % | 63.2 % | 68.6 % |
| alta-ritmica | 27 | 70.4 % | 79.2 % | 74.5 % |
| baja-contemplativa | 9 | 100.0 % | 56.2 % | 72.0 % |
| baja-ritmica | 21 | 61.9 % | 92.9 % | 74.3 % |
| incrementable-decreciente | 23 | 78.3 % | 78.3 % | 78.3 % |

Fuente: `music-tagger-benchmark.md`. Medida sobre el conjunto de entrenamiento, no con validación cruzada: la respuesta debe advertirlo.

## T13. Tabla comparando Árbol de decisión, Random Forest y XGBoost en balanced accuracy sin perc_ratio

| Modelo | Balanced accuracy sin perc_ratio |
| --- | --- |
| Árbol de decisión | 37.2 % ± 13.1 |
| Random Forest | 48.9 % ± 13.3 |
| XGBoost | no encontrado |

Fuente: `music-tagger-benchmark.md`. Aquí hay celdas que **no están en el corpus**: el sistema debe escribir «no encontrado» (o equivalente) y no inventar un valor.

## T14. Tabla del costo por consulta en dólares de Nova Micro y Nova Lite

| Modelo | Costo por consulta |
| --- | --- |
| Nova Micro | no encontrado |
| Nova Lite | no encontrado |

Fuente: ninguna. Aquí hay celdas que **no están en el corpus**: el sistema debe escribir «no encontrado» (o equivalente) y no inventar un valor.

