# Puntos clave por documento (lista de verificación para el resumen)

2026-11-05. Sirve para evaluar la ruta `resumen_documento` sobre los 5 documentos de `corpus_demo/music-tagger`.

## Cómo usarla

- Pide al sistema el resumen de cada documento (por ejemplo: «¿Cuáles son los puntos importantes de X?»).
- Marca cuántos puntos de la lista aparecen en la respuesta: **cobertura = puntos cubiertos ÷ total de puntos del documento**.
- Cuenta aparte las **afirmaciones del resumen que no están en el documento** (deben ser 0).
- Un punto cuenta como cubierto si la idea está, aunque use otras palabras.

## Qué verifiqué y qué no

- Verificado por código: la frase ancla de cada punto aparece literalmente en el documento (44 de 44).
- **No verificable por código: qué es «importante».** Esa selección es mía. Quita, agrega o reordena los puntos según tu criterio antes de usar la lista como referencia.
- Las anclas son para que puedas ubicar cada punto; el sistema no tiene que citarlas.

## `music-tagger-benchmark.md`

| # | Punto que el resumen debe cubrir | Ancla en el documento |
| --- | --- | --- |
| 1 | Dataset de 96 canciones en 5 clases; `baja-contemplativa` (9) es la minoritaria | «Se utilizó un dataset compuesto por 96 canciones» |
| 2 | HPSS concentra ~87 % del tiempo de extracción por segmento | «HPSS acumula» |
| 3 | Ningún kernel reducido (17, 11, 9) pasó el umbral de aceptación | «Ninguna variante pasó el umbral» |
| 4 | Se eliminó HPSS y `perc_ratio` del pipeline: Random Forest -3.6 puntos, dentro del ruido (intervalos solapados) | «Se elimina HPSS y la feature» |
| 5 | Con HPSS, 16 workers es el más rápido (3.70 s/canción) | «16 workers es el más rápido por canción» |
| 6 | Sin HPSS el orden se invierte: 1 worker más rápido (2.50 s/canción) y 16 el más lento | «1 worker es el más rápido (2.50 s/canción)» |
| 7 | Referencia vigente: Random Forest 48.9 % ± 13.3 de balanced accuracy (5-fold) | «Random Forest en 48.9 % ± 13.3 de balanced accuracy» |
| 8 | Embeddings MERT: silhouette ~0.0085, sin un cluster limpio por categoría | «no hay un cluster limpio por categoría» |
| 9 | Limitaciones: timbre (flatness/zcr) y multimodalidad por género (20 subgéneros) | «multimodalidad por género» |

## `tagger-music-genesis.md`

| # | Punto que el resumen debe cubrir | Ancla en el documento |
| --- | --- | --- |
| 1 | Documento histórico: la fuente vigente de cifras es `music-tagger-benchmark.md` | «Este documento es histórico» |
| 2 | Arquitectura de dos rutas (A: DSP clásico, B: CLAP zero-shot) combinadas con un router de confianza | «Sistema de clasificación de intensidad/ritmo con dos rutas independientes» |
| 3 | Resultados históricos: lineal 38.7 % global, árbol 59.7 %, Random Forest 73.9 %, CLAP 16.8 % | «mejor resultado histórico» |
| 4 | Fórmulas de score de energía y de ritmo, con normalización por percentiles p5/p95 | «score_energia = 0.35*noise_n» |
| 5 | No asumir que el 73.9 % es reproducible sin re-verificar contra el dataset actual | «No asumir 73.9% reproducible sin re-verificar contra el dataset actual» |
| 6 | Descartes: score aditivo único (v1), reducción de 12 a 9 parámetros, etiquetado de género vía API | «Score aditivo único (v1)» |
| 7 | Auditoría: el SR vigente es 22050 (no 44100) | «el SR vigente hoy es 22050» |
| 8 | Retroceso de dataset de 128 a 81 canciones documentado | «Retroceso de dataset 128→81 canciones» |
| 9 | Bugs conocidos: mismatch de esquema de columnas, resumibilidad rota y crash al loguear fallos | «Mismatch de esquema de columnas» |

## `PLAN-fewshot-mert-prototipos.md`

| # | Punto que el resumen debe cubrir | Ancla en el documento |
| --- | --- | --- |
| 1 | Objetivo: eliminar la calibración global por género y permitir categorías con pocos ejemplos | «eliminar la calibración global por género» |
| 2 | Backbone `m-a-p/MERT-v1-95M`, mono a 24000 Hz, sin fine-tuning | «m-a-p/MERT-v1-95M» |
| 3 | Caché de embeddings en `.npy` obligatorio para la curva k-shot | «embeddings guardados en `.npy` por canción» |
| 4 | Fase 0 con criterio de corte explícito antes de construir nada | «Criterio de corte, explícito y no negociable» |
| 5 | Fase 1: baseline leave-one-out con multi-prototipo (k-means) | «Fase 1 — Baseline de prototipos con leave-one-out» |
| 6 | Fase 2: curva k-shot, cuántas canciones debe elegir el usuario | «Fase 2 — Curva de k-shot» |
| 7 | Fase 3: gate híbrido con DSP para `incrementable-decreciente` | «gate híbrido» |
| 8 | Núcleo (Fases 0-3) estimado en ~2 días | «Total núcleo (Fases 0-3)» |
| 9 | Regla de reporte: un hallazgo negativo bien documentado vale tanto como uno positivo | «Un hallazgo negativo bien documentado» |

## `fewshot-resultados.md`

| # | Punto que el resumen debe cubrir | Ancla en el documento |
| --- | --- | --- |
| 1 | Solo se ejecutó el caché y parte de la Fase 0; las Fases 1-3 no se ejecutaron | «No hay ninguna accuracy de clasificación por prototipos» |
| 2 | La Fase 0 quedó incompleta: falta el silhouette por género y no hay decisión registrada | «La Fase 0 quedó incompleta» |
| 3 | `separability.py` calcula solo la versión por categoría | «calcula solo la versión por categoría» |
| 4 | Silhouette global 0.0085 | «Silhouette global» |
| 5 | `alta-ritmica` y `baja-ritmica` tienen silhouette negativo | «tienen silhouette negativo» |
| 6 | Embeddings: promedio de los 13 estados ocultos de MERT, un vector de 768 dimensiones por canción | «cada uno de los 13 estados ocultos» |
| 7 | Carga a 24000 Hz (el pipeline DSP usa 22050 Hz) | «24000 Hz» |

## `async-music-fetch-engine-README.md`

| # | Punto que el resumen debe cubrir | Ancla en el documento |
| --- | --- | --- |
| 1 | Descarga de música desde YouTube/Spotify en lotes y con ejecución multihilo | «descarga física de música» |
| 2 | Un candidato con score ≥ 60 se marca `successful`; si no, `incorrect` | «Si el score obtenido es igual o superior a 60» |
| 3 | Cinco tablas SQLite: jobs, tracks, attempts, retries y spotify_tokens | «Cinco tablas» |
| 4 | `THREADS` (descargas en paralelo, default 3) y riesgo de bloqueo por detección de bot | «cantidad de descargas en paralelo» |
| 5 | `cookies.txt` para contenido con autenticación; la sesión expira y no se renueva sola | «cookies.txt» |
| 6 | Fallback `notube` solo en casos acotados (geo_restricted, último recurso) | «notube» |
| 7 | `musictools` es independiente de `app`; `check_boundaries.py` verifica las reglas | «check_boundaries.py» |
| 8 | Docker es una opción, no un requisito; `journal_mode=DELETE` por el bind mount de Windows | «PRAGMA journal_mode=DELETE» |
| 9 | Optimización de metadata: de ~38-39 s a ~6.6 s por canción | «~6.6 segundos» |
| 10 | No existe un endpoint `/retry`: reintentar es volver a llamar a la ruta de descarga | «No existe un endpoint `/retry` separado» |

## Observaciones sobre los documentos

- `tagger-music-genesis.md` se declara histórico: un buen resumen debe **decirlo** y no presentar sus cifras como vigentes.
- `PLAN-fewshot-mert-prototipos.md` es un plan y `fewshot-resultados.md` dice qué se ejecutó: un resumen del plan no debe dar por hechas las fases 1-3.
- `music-tagger-benchmark.md` es el documento más largo (≈28 mil caracteres); es el que más probablemente quede incompleto si el resumen se arma con pocos fragmentos.
