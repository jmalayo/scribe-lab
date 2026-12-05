# Calibración del juez `qwen3:8b`

**Estado vigente: 28/30 de acuerdo, el juez sirve para el resto, incluidas las «correctas».** <mark>Por estrato: correctas 8/10, falsas negaciones 10/10 y alucinaciones 10/10.</mark> 0 llamadas al LLM.

| Caso | Pregunta | Juez | Etiqueta humana | Motivo |
| --- | --- | --- | --- | --- |
| J21 | `q006` | correcta | parcial | Omite la razón central (ambos modelos empeoran y la feature quedó en el top 2) |
| J29 | `q019` | correcta | parcial | Omite el efecto (ventana a la mitad) y que el SR vigente es 22050 |

| Pieza | Valor |
| --- | --- |
| Muestra | Estratificada, semilla 42, sin respuestas repetidas; 16 de `v1` y 14 de `v2b`; orden mezclado |
| Para etiquetar | [calibracion_juez.csv](../results/calibracion_v1/calibracion_juez.csv): caso, pregunta, respuesta del modelo, los 10 fragmentos que vio (recuperados de nuevo con la misma búsqueda, sin LLM), `gold_span`, respuesta esperada y `veredicto_humano` vacío (correcta, parcial, falsa_negacion, alucinacion o abstencion_correcta) |
| Veredicto del juez | Aparte, en [veredictos_juez.csv](../results/calibracion_v1/veredictos_juez.csv) |
| Acuerdo | Con `PHASE = "acuerdo"`, `run.py` cruza [calibracion_juez_final.csv](../results/calibracion_v1/calibracion_juez_final.csv) (por `caso_original`) con el estrato del juez y escribe [acuerdo.json](../results/calibracion_v1/acuerdo.json) |

## Dónde estamos

- **El juez es generoso con las parciales:** 2 de 10 «correctas» eran parciales para la etiqueta humana.
- **Una primera versión de la etiqueta tenía tres filas corridas (J25 a J27)** y daba 26/30; la etiqueta corregida da 28/30.
- `q018` (J04) y `q109` (J26) son falsas negaciones por fallo de recuperación: el fragmento con la respuesta no llegó al modelo.
- La respuesta esperada va como columna extra porque las preguntas sin respuesta no tienen `gold_span`.

## Reproducir

```bash
python experiments/judge-calibration/run.py
```

Con `PHASE = "exportar"` escribe los dos CSV; con `PHASE = "acuerdo"` lee las etiquetas y calcula el acuerdo.
