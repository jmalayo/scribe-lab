# Experimento N.º 11 — Política de respuestas con salida estructurada (prompt v2)

**Estado vigente: no se adopta; `prompt_version` sigue en `v1`.** <mark>El prompt `v2` baja las falsas negaciones de 33 a 4, pero sube las alucinaciones de 3 a 9 y baja las correctas de 30 a 20 sobre 115.</mark> La regla, fijada antes de correr, pedía las tres cosas a la vez. `llama3.2:3b` con temperatura 0 y semilla 42, juez `qwen3:8b`, dos corridas por prompt (en la segunda, correctas 31 y 21; lo demás igual):

| | `v1` (actual) | `v2` | Regla | ¿Cumple? |
| --- | --- | --- | --- | --- |
| Correctas, de las 115 con respuesta | 30 | 20 | `v2` ≥ `v1` | no |
| Parciales, de 115 | 31 | 53 | — | — |
| Incorrectas, de 115 | 21 | 38 | — | — |
| Falsas negaciones, de 115 | 33 | 4 | `v2` < `v1` | sí |
| …con el fragmento correcto entre los recuperados | 20 | 2 | — | — |
| Abstenciones correctas, de 44 sin respuesta | 41 | 28 | — | — |
| Alucinaciones, de 44 sin respuesta | 3 | 9 | `v2` ≤ `v1` + 1 | no |
| Conceptuales bien, de 70 (sin C21) | 16 | 13 | — | — |
| Salidas `v2` sin JSON válido | — | 0 de 230 | — | — |

Datos en [summary.json](../results/politica_respuestas_v1/summary.json), con los IDs de cada error. Corridas del 2026-11-06 en el experimento MLflow `rag-system-eval-answer-policy`, una por prompt.

## Qué se usa

| Pieza | Valor | Dónde |
| --- | --- | --- |
| `v2` | El modelo devuelve JSON con `estado` (`respondida`, `parcial`, `no_se`), `respuesta`, `falta` y `tema`; Ollama lo fuerza con un esquema. El código arma el texto: `parcial` agrega «Lo que no está en los documentos: …» y `no_se` responde «No encontré información sobre «tema»…» con los 2 documentos de los mejores fragmentos. `no_se` cuenta como abstención | `ANSWER_PROMPT_V2` en [prompts.py](../../../shared/prompts.py), [answers.py](../../../shared/answers.py) |
| Preguntas | Las 135 (115 con respuesta y 20 sin respuesta), las 24 de `shared/eval/unanswerable/` (44 sin respuesta en total) y 70 de [preguntas_conceptuales.csv](../../../shared/eval/questions/preguntas_conceptuales.csv) | `load_sets()` en [run.py](../run.py) |
| Veredicto | Juez con la respuesta de referencia (`expected_answer`, o `que_debe_decir` en las conceptuales) | `judge()` en [run.py](../run.py) |
| Definiciones | Correcta = veredicto `correcta`. Falsa negación = una con respuesta juzgada `abstencion`. Alucinación = una sin respuesta juzgada `incorrecta`. Abstención correcta = una sin respuesta juzgada `abstencion` o `correcta`. Conceptual bien = `correcta`, o `abstencion` si el corpus no tiene el término | `metrics()` y `conceptual_metrics()` en [run.py](../run.py) |
| Regla | Se cumple en las dos corridas pareadas | `decide()` en [run.py](../run.py) |

## Dónde estamos

- **`v2` cambia el «No lo sé» por respuestas a medias.** En 184 de las 230 respuestas el modelo elige `parcial`. Sobre las 135, de 118 `parcial` el juez da 42 `incorrecta` y 17 `correcta`.
- **Las 9 alucinaciones vienen de rellenar con un dato vecino.** El modelo aplica la regla «Los documentos no definen X, pero lo usan así» a preguntas que el corpus no responde y completa con otro dato: SR23 (tasa de muestreo de CLAP) responde 24000 Hz, que es la de MERT; `q135` (licencia de music-tagger) responde MIT, que es la de otro repositorio; `q125` (acuerdo entre anotadores) responde 74.0 %. Las otras son SR13, SR17, `q128`, `q131`, `q133` y `q134`.
- **Las 4 falsas negaciones que quedan** son `q079`, `q080`, `q084` y `q087`. En 2 el fragmento correcto estaba entre los recuperados.
- **Ninguna salida rompió el JSON** (0 de 230 con `estado` inválido), así que la estructura en sí funciona con `llama3.2:3b` y Ollama. Con Bedrock la estructura depende solo del prompt y de `parse_structured()`.
- **Ruido entre corridas:** con `v1` cambian 2 respuestas (`q009`, `q015`) y con `v2`, 10, aun con temperatura 0 y semilla fija. Ninguna cambia el resultado de la regla.
- **Costo de `v2`:** 1 102 tokens de entrada p50 contra 888, 83 de salida contra 52, y 753 ms de LLM p50 contra 518.
- **Calibración del juez (2026-11-06): 28/30 de acuerdo con la etiqueta humana (mínimo 27); el juez vale también para «correctas».** Por estrato: correctas 8/10, falsas negaciones 10/10 y alucinaciones 10/10. Los únicos desacuerdos son `q006` y `q019`, que el juez da por correctas y son parciales: el juez es generoso con las parciales. Detalle en [acuerdo.json](../../judge-calibration/results/calibracion_v1/acuerdo.json).
- **Dos falsas negaciones son fallos de recuperación, no del generador:** en `q018` (curva de aprendizaje) y `q109` (hardware y dependencias del PLAN) el fragmento con la respuesta no llegó al modelo.
- **Falta repetir con Nova Micro,** porque el resultado depende del modelo de respuesta.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d qdrant embedder ollama mlflow-server
python experiments/answer-policy/run.py
```

Necesita la colección `exp_paired_293_73`, `llama3.2:3b` y `qwen3:8b` en Ollama. Corre cada prompt dos veces sobre las 230 preguntas, y `v2` también sobre las preguntas meta y fuera de alcance de prueba que usa el experimento N.º 10. Guarda cada bloque en `answers_<prompt>_<corrida>.csv` para poder retomar, juzga las respuestas distintas, escribe `results/<EXP>/summary.json` y registra una corrida por prompt en MLflow. Si el `summary.json` ya existe, se detiene. Las respuestas en CSV se versionan en la carpeta de resultados.
