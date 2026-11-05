# Piloto — ¿El límite es la capacidad del modelo? (llama3.1:8b como generador)

**Estado vigente: indicativo, no sirve para adoptar nada.** <mark>En 5 casos del experimento N.º 12 en los que `llama3.2:3b` falló, `llama3.1:8b` acierta los 5 con el prompt `v1` y 4 con `v2b`; con `v2b` repite la alucinación de `q125` («74.0 %»).</mark> Es un piloto de una corrida, temperatura 0 y semilla 42, con el juez `qwen3:8b` todavía sin calibrar (ver la calibración del juez).

| Caso | Tipo | 3B `v1` → 8B `v1` | 3B `v2b` → 8B `v2b` |
| --- | --- | --- | --- |
| `q125` | Sin respuesta (acuerdo entre anotadores) | abstención → correcta (se abstiene) | incorrecta → incorrecta («74.0 %») |
| `q133` | Sin respuesta (modelo de CPU) | abstención → correcta (se abstiene) | incorrecta → correcta (se abstiene) |
| `q011` | Con respuesta | abstención → correcta | parcial → correcta |
| `q044` | Con respuesta | abstención → correcta | abstención → correcta |
| `q083` | Con respuesta, cifras de una tabla | incorrecta → correcta | correcta → correcta |

En las sin respuesta, el juez marca «correcta» una abstención («No se menciona…»), que cuenta como abstención correcta. Datos en [summary.json](../results/piloto_8b_v1/summary.json).

## Qué se usa

| Pieza | Valor |
| --- | --- |
| Protocolo | Evaluador validado sin LLM (recalcula correctas 30, falsas negaciones 33 y alucinaciones 3 de la base del N.º 11); piloto de 5 casos de tipos distintos; una corrida. 19 llamadas al LLM: 10 de generación y 9 del juez |
| Pipeline | El del experimento N.º 11, con `llama3.1:8b-instruct-q4_K_M` como generador |

## Dónde estamos

- **Apunta a que el límite es el modelo de 3B:** con el mismo contexto y el mismo prompt, el 8B responde las tres preguntas en las que el 3B daba «No lo sé» o se equivocaba, y se abstiene en las dos sin respuesta.
- **El JSON con estado (`v2b`) sigue empujando a responder:** `q125` vuelve a dar el 74.0 % del router como acuerdo entre anotadores.
- **Cinco casos no alcanzan para estimar nada;** la decisión queda para Nova Micro.

## Reproducir

```bash
python experiments/model-capacity/run.py
```

Necesita `llama3.1:8b-instruct-q4_K_M` y `qwen3:8b` en Ollama y la colección `exp_paired_293_73`.
