# Experimento N.º 8 — Enrutador de preguntas sobre embeddings

**Estado vigente: no se adopta.** <mark>El clasificador queda en modo sombra: registra en `consultas` la ruta que sugiere y su confianza, pero toda pregunta que no sea un saludo se responde con los documentos.</mark> Los saludos, agradecimientos y despedidas los reconoce una regla de frases cerradas y reciben un mensaje fijo sin buscar ni llamar al LLM. Sobre `shared/eval/router/preguntas_enrutador.csv` (198 de entrenamiento, 108 de prueba y 24 difíciles) y las 135 preguntas de contenido, con los vectores de `paraphrase-multilingual-MiniLM-L12-v2`:

| | TF-IDF de caracteres | Embeddings + regresión logística | Embeddings + k vecinos |
| --- | --- | --- | --- |
| Hiperparámetro elegido por validación cruzada | `C=10` (fijo) | `C=100` | `k=10` |
| Acierto en prueba, sin umbral | 0.796 (86/108) | 0.870 (94/108) | 0.704 (76/108) |
| Acierto en difíciles, sin umbral | 0.583 (14/24) | 0.792 (19/24) | 0.542 (13/24) |
| Preguntas de contenido desviadas, sin umbral (de 149) | 58 | 49 | 106 |
| Umbral de confianza calibrado | — | 0.90 | 0.75 |
| Preguntas de contenido desviadas, con umbral (de 149) | — | 5 | 4 |
| Acierto en las otras 8 rutas, con umbral (de 96) | — | 0.594 | 0.354 |

Las 149 preguntas de contenido son las 135 del set más las 14 difíciles cuya ruta es `corpus`; una desviada es una que el clasificador manda a otra ruta. Por debajo del umbral, la pregunta va a `corpus`. Datos en [summary.json](../results/enrutador_v1/summary.json). Corridas del 2026-11-05 en el experimento MLflow `rag-system-eval-router`, una por brazo.

## Qué se usa

| Pieza | Valor | Dónde |
| --- | --- | --- |
| Set de rutas | 330 preguntas sintéticas en 9 rutas: 22 de entrenamiento y 12 de prueba por ruta, más 24 difíciles (todas de prueba) | [preguntas_enrutador.csv](../../../shared/eval/router/preguntas_enrutador.csv) |
| Preguntas de contenido | Las 135 de `shared/eval/questions/`; ninguna entra al entrenamiento | `load_questions()` en [data.py](../../../shared/eval/data.py) |
| Vectores | Los mismos de la búsqueda: TEI con `paraphrase-multilingual-MiniLM-L12-v2`, normalizados y sin prefijos | `get_embedder()` en [ingest.py](../../../shared/ingest.py) |
| Hiperparámetro | Validación cruzada de 5 particiones sobre entrenamiento, por acierto | `choose_hyperparameter()` en [run.py](../run.py) |
| Umbral | Fijada antes de correr: el que da más acierto en las otras rutas sin desviar ninguna pregunta `corpus`, con las probabilidades de la validación cruzada sobre entrenamiento. Nunca se mira la prueba | `choose_threshold()` en [run.py](../run.py) |
| Regla de adopción | Fijada antes de correr: 0 preguntas de contenido desviadas de 149, al menos 90 % de acierto en las otras rutas y superar a TF-IDF sin umbral | `decision()` en [run.py](../run.py) |
| Modelo exportado | Pesos de la regresión logística, el umbral y el nombre del embedder; la app los aplica con numpy, sin scikit-learn | `router.npz` en [results](../results/enrutador_v1/) y [app/config/](../../../app/config/router.npz) |

## Dónde estamos

- **Ningún brazo cumple la regla.** Con su umbral, la regresión logística todavía desvía 5 de las 149 preguntas de contenido, todas a `resumen_documento`, y solo acierta el 59.4 % de las otras rutas. Bajar el umbral recupera rutas, pero desvía más preguntas.
- **El clasificador confunde tema con forma.** Sin umbral, de las 135 preguntas de contenido manda 28 a `resumen_documento` (las que nombran un documento, por ejemplo «¿Qué hallazgo… aparece en `music-tagger-benchmark.md`…?»), 10 a `estadistica_corpus` (las que piden cifras), 6 a `tabla_personalizada` y 3 a `fuera_de_alcance`.
- **Los ejemplos de `corpus` del set no se parecen a las preguntas reales.** Son 22 preguntas cortas y genéricas; las 135 son largas, nombran documentos y piden datos concretos. La curva de aprendizaje sigue subiendo (0.769 con 54 ejemplos, 0.815 con 99 y 0.870 con 198), así que más ejemplos ayudan.
- **Variante fuera del protocolo:** agregar la mitad de las 135 al entrenamiento como `corpus` y evaluar con la otra mitad (dos vueltas) deja 4 desviadas de 135 con umbral 0.5 y 83.9 % de acierto en las otras rutas. Mejora, pero tampoco cumple la regla. Está en `variante_fuera_de_protocolo_mitad_135_en_train` del `summary.json`.
- **La regla de saludos no da falsos positivos:** reconoce los 34 `saludo_cortesia` del set y ninguna de las 296 preguntas de otras rutas ni de las 135 de contenido. Se ajustó mirando ese mismo set, así que la cobertura no es una medida independiente.
- **El enrutador cuesta casi nada:** la pregunta se vectoriza una vez y ese vector se reutiliza en la búsqueda densa; clasificar es un producto de matrices de 9 × 384.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d embedder mlflow-server
python -m experiments.router.run
```

Vectoriza las 330 preguntas del set y las 135 de contenido con el TEI del puerto 1010, entrena los tres brazos, escribe `results/<EXP>/summary.json` y `results/<EXP>/router.npz`, y registra una corrida por brazo en MLflow. Si el `summary.json` ya existe, se detiene; para otra corrida se cambia `EXP`. Para servir un modelo nuevo se copia su `router.npz` a `app/config/router.npz`.
