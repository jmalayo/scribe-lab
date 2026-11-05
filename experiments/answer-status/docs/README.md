# Experimento N.º 12 — Estado binario en el prompt actual (v2a y v2b)

**Estado vigente: no se adopta ninguna variante; `prompt_version` sigue en `v1` y la segunda oportunidad del experimento N.º 10 sigue apagada.** <mark>Pedir el `estado` en JSON, aun sin cambiar el texto del prompt actual, hace que `llama3.2:3b` responda preguntas que antes contestaba con «No lo sé»: las alucinaciones pasan de 3 a 10 (v2a) y a 12 (v2b) sobre 44.</mark> Las dos variantes bajan mucho las falsas negaciones, y v2b sube las correctas. La regla, fijada antes de correr, se cumple igual en las dos corridas:

| | `v1` (base) | `v2a` | `v2b` | Regla |
| --- | --- | --- | --- | --- |
| Correctas, de 115 | 30 / 31 | 29 / 29 | 33 / 33 | ≥ base − 1 |
| Alucinaciones, de 44 sin respuesta | 3 / 3 | 10 / 10 | 12 / 12 | ≤ base + 1 |
| Falsas negaciones, de 115 | 33 / 33 | 9 / 9 | 5 / 5 | ≤ base |
| ¿Cumple? | — | no (alucinaciones; correctas en la corrida 2) | no (alucinaciones) | — |
| Abstenciones correctas, de 44 | 41 | 33 | 32 | — |
| Conceptuales bien, de 70 | 16 | 17 | 15 | — |
| Meta que terminan en `no_se`, de 15 | — | 6 | 1 | — |
| Tokens de entrada / salida p50 | 888 / 52 | 930 / 61 | 963 / 61 | — |
| Latencia del LLM p50 | 518 ms | 599 ms | 594 ms | — |

Cada celda con dos números es corrida 1 / corrida 2. Entre corridas de una misma variante cambia una sola respuesta (`q015`). Datos en [summary.json](../results/estado_binario_v1/summary.json) y las respuestas juzgadas en [answers_juzgadas.csv](../results/estado_binario_v1/answers_juzgadas.csv). Corridas del 2026-11-06 en el experimento MLflow `rag-system-eval-answer-status`, una por variante.

## Qué se usa

| Pieza | Valor | Dónde |
| --- | --- | --- |
| `v2a` | El prompt `v1` sin cambios, más: devolver JSON con `estado` (`respondida` o `no_se`) y `respuesta`. Ollama lo fuerza con un esquema de dos estados | `ANSWER_PROMPT_V2A` en [prompts.py](../../../shared/prompts.py), `BINARY_SCHEMA` en [answers.py](../../../shared/answers.py) |
| `v2b` | `v2a` más: «Usa "no_se" solo si el contexto no tiene nada que responda la pregunta. Si el contexto responde una parte, responde esa parte.» Sin `parcial` y sin la regla «no lo define, pero lo usa así» | `ANSWER_PROMPT_V2B` en [prompts.py](../../../shared/prompts.py) |
| Base | Las dos corridas de `v1` del experimento N.º 11, ya juzgadas: mismo modelo, semilla 42, temperatura 0 y juez | `base_answers()` en [run.py](../run.py) |
| Sets, juez y definiciones | Los del experimento N.º 11: las 135, las 24 sin respuesta extra (44 sin respuesta), 70 conceptuales y `qwen3:8b`. Además, las 15 meta de prueba | [README del N.º 11](../../answer-policy/docs/README.md) |
| Regla | Correctas ≥ base − 1 (tolerancia por el ruido entre corridas), alucinaciones ≤ base + 1 y falsas negaciones ≤ base, en las dos corridas. Si cumplen las dos variantes, la de menos falsas negaciones | `decide()` en [run.py](../run.py) |

## Dónde estamos

- **El JSON en sí cambia la conducta del modelo.** Con el mismo texto que `v1`, `v2a` deja de abstenerse en 7 preguntas sin respuesta. Ejemplos: `q127` (versión de librosa) responde «la versión de librosa con una tasa de 22050 Hz»; `q128` (tempo promedio) inventa 0.0881, o 88.1 BPM con `v2b`; `q133` (modelo de CPU) deduce «16 núcleos» porque el benchmark usa 16 workers.
- **Alucinaciones de `v2a`:** SR23, `q118`, `q122`, `q123`, `q125`, `q127`, `q128`, `q131`, `q133` y `q135`. **De `v2b`:** las mismas más SR19 y SR22 (que calcula 48 horas multiplicando 96 × 60 × 60).
- **Las 12 alucinaciones de `v2b`, revisadas a mano contra el corpus, son errores del modelo y no del juez.** 6 toman un dato real atribuido a otra cosa: SR23 (24000 Hz es la tasa de MERT), `q135` (MIT es la licencia de otro repositorio), `q125` (74.0 % es el acuerdo del router), `q131` (las importancias son del Random Forest), `q123` (0.959 y 0.888 son de otra tabla) y `q122` («minutos» es por iteración sin caché, no por canción). 4 inventan el dato: `q128` (88.1 BPM), `q133` (16 núcleos), SR22 (supone una hora por canción y además calcula mal) y `q118` (inventa el motivo). `q127` no da ninguna versión, pero tampoco se abstiene. SR19 empieza con «no lo menciona», pero luego invierte el README: dice que se procesa contenido premium cuando el README dice lo contrario. Es la única dudosa, y como mucho sería `parcial`.
- **McNemar exacto pareado entre `v1` y `v2b`, igual en las dos corridas.** En falsas negaciones, `v2b` corrige 29 y agrega 1 (`q049`): 29/1, p = 5.8 × 10⁻⁸. En alucinaciones, agrega 9 y no corrige ninguna: 0/9, p = 0.0039. Las 3 de `v1` (`q118`, `q123`, `q135`) siguen en `v2b`. Las dos diferencias son significativas y van en sentidos opuestos.
- **Falsas negaciones que quedan:** con `v2a`, `q044`, `q049`, `q053`, `q057`, `q068`, `q089`, `q090`, `q099` y `q109`; con `v2b`, `q044`, `q049`, `q089`, `q090` y `q099`. En todas las de `v2b` el fragmento correcto estaba entre los recuperados.
- **Para la segunda oportunidad, `v2a` deja más preguntas meta en `no_se` (6 de 15) que `v2b` (1 de 15).** Con cualquiera de las dos, ninguna de las 135 que terminan en `no_se` (12 con `v2a`, 8 con `v2b`) tiene `meta_capacidad` o `fuera_de_alcance` como ruta ganadora, así que la regla 3 del experimento N.º 10 se cumpliría.
- **Ningún JSON inválido** en las 980 respuestas.
- **Falta repetir con Nova Micro,** con Bedrock sin un esquema que fuerce el JSON.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d qdrant embedder ollama mlflow-server
python experiments/answer-status/run.py
```

Necesita los resultados del experimento N.º 11 (la base y su `answers_juzgadas.csv`) y del N.º 10 (`router_reentrenado.npz`), la colección `exp_paired_293_73`, `llama3.2:3b` y `qwen3:8b`. Guarda cada bloque en `answers_<prompt>_<corrida>.csv` para poder retomar, juzga las respuestas distintas, escribe `results/<EXP>/summary.json` y registra una corrida por variante en MLflow. Si el `summary.json` ya existe, se detiene.
