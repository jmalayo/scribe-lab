# Fallback conversacional después del «No lo sé» (ruta `conversacion_retroalimentacion`)

**Estado vigente: activo.** <mark>Cuando la respuesta `v1` es exactamente «No lo sé según el contexto proporcionado.», el clasificador reentrenado decide: saludo con confianza ≥ 0.90 → respuesta de cortesía; `conversacion_retroalimentacion` ≥ 0.60 → «Entendido. ¿Quieres que busque más a fondo, te muestre la fuente o retomemos la conversación?»; `meta_capacidad` o `fuera_de_alcance` → sus plantillas; cualquier otra cosa → se mantiene el «No lo sé».</mark> Verificado sin LLM con las respuestas `v1` guardadas, igual en las dos corridas:

| Regla, fijada antes de activar | Resultado | ¿Cumple? |
| --- | --- | --- |
| 0 de 135 respuestas cambian | 0/135 | sí |
| Como máximo 2 de 42 sin respuesta reciben el fallback o una plantilla | 0/42 | sí |
| 0 de 130 preguntas de contenido tomadas por la ruta nueva | 0/130 | sí |
| ≥ 8 de 10 ejemplos de prueba interna van a la ruta nueva o a saludo | 9/10 (con los umbrales, 8/10 reciben fallback) | sí |

Las meta en «No lo sé» siguen yendo a su plantilla en 9/10. 0 llamadas al LLM. Datos en [summary.json](../results/fallback_conversacional_v1/summary.json).

## Qué se usa

| Pieza | Valor |
| --- | --- |
| Ejemplos | 30 de entrenamiento y 10 de prueba interna, en registro coloquial peruano: agradecimientos con valoración, despedidas con continuación, expresiones coloquiales y comentarios sobre la respuesta | [preguntas_retroalimentacion.csv](../../../shared/eval/router/preguntas_retroalimentacion.csv) |
| Clasificador | La regresión logística de la opción A del N.º 9 (`C=100`) con los 30 ejemplos añadidos, sin umbral propio; exportado a `app/config/router_segunda_oportunidad.npz` |
| Umbrales | `FALLBACK_THRESHOLDS` en [router.py](../../../shared/router.py) |

## Dónde estamos

- **Prueba interna:** «Gracias, me ayudó bastante para mi informe» va a `resumen_documento` (0.58) y se queda en «No lo sé»; «Ah ya, bacán» va a saludo con 0.64, por debajo del 0.90, y también se queda.
- **Solo cambian respuestas que ya iban a ser «No lo sé»,** por la igualdad estricta con la frase de `v1`.
- **Prueba a ciegas (2026-11-06), 11 mensajes nuevos, cada uno en una sesión sin historial: cobertura 8/11** contando como fallo toda respuesta que sea «No lo sé» (9/11 si solo cuenta la frase exacta). 11 llamadas al LLM. Detalle en [prueba_a_ciegas.json](../results/fallback_conversacional_v1/prueba_a_ciegas.json).

  | Resultado | Mensajes |
  | --- | --- |
  | Fallback de retroalimentación | «Gracias, era el resultado esperado» (0.96), «Listo, quedamos así entonces ¿Algun pendiente que falte?» (0.63), «Vamos bien, sigue respondiendo…» (0.79), «Listo tengo lo que pdo colcoar…» (0.98) |
  | Cortesía | «Listo gracias por la información!» (0.97), «Capo! totalmente agradecido» (0.95), «Gracias! continuamos más tarde» (0.92) |
  | «No lo sé» exacto, sin fallback | «La información no esta bien extraida» (corpus, 0.69), «Por favor agradecería buscar más a fondo» (corpus, 0.68) |
  | «No lo sé» con texto añadido, que la igualdad estricta no toma | «Que comes que adivinas» |
  | Respuesta del LLM | «Estamos yendo por mal camino»: no es «No lo sé», pero responde con contenido que nadie pidió («Sí, estamos yendo por mal camino. El proyecto está superado…») |

- **Las tres de cortesía reciben la plantilla de saludo («¡Hola! Respondo preguntas…»),** no un «de nada»: como frases completas no las reconoce la regla de cierres, así que el mensaje no corresponde a un agradecimiento.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d embedder
python experiments/router-fallback-conversation/run.py
```
