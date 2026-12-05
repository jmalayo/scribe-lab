# Experimento N.º 10 sobre v1 — Segunda oportunidad después del «No lo sé» exacto

**Estado vigente: cumple y está activa** (`router.fallback_model_path` en [pipeline.yaml](../../../app/config/pipeline.yaml)). <mark>Con el prompt `v1`, la abstención se detecta por igualdad estricta con «No lo sé según el contexto proporcionado.»; si el clasificador reentrenado del N.º 10 da `meta_capacidad` o `fuera_de_alcance`, la respuesta pasa a ser su mensaje fijo.</mark> Reevaluado sin LLM con las respuestas `v1` ya guardadas, igual en las dos corridas:

| Regla (la del N.º 10) | Resultado | ¿Cumple? |
| --- | --- | --- |
| Como máximo 2 de las 42 sin respuesta redirigidas | 0/42 (31 terminan en «No lo sé») | sí |
| ≥ 90 % de las meta y fuera de alcance en «No lo sé» bien redirigidas | 9/10 meta (falla R2-33, que va a `estado_conversacion` con 0.92) | sí, sin margen |
| 0 de 135 cambios | 0/135 (48 terminan en «No lo sé», ninguna con ruta activa) | sí |

El evaluador se validó antes reproduciendo el resultado original del N.º 10 con sus propias respuestas. 0 llamadas al LLM. Datos en [summary.json](../results/segunda_oportunidad_v1_texto/summary.json).

## Qué se usa

| Pieza | Valor |
| --- | --- |
| Respuestas `v1` | Las 135 y las 24 sin respuesta extra del experimento N.º 11; las 15 meta de prueba del experimento N.º 9 |
| Clasificador | `router_reentrenado.npz` del N.º 10, sin umbral, copiado a `app/config/router_segunda_oportunidad.npz` |
| En el servicio | `Router.second_chance()` en [router.py](../../../shared/router.py), aplicado en [pipeline.py](../../../shared/pipeline.py) solo cuando la respuesta es la frase exacta; esa respuesta queda además registrada como abstención |

## Dónde estamos

- **Las 12 fuera de alcance de prueba no se evaluaron con `v1`:** solo existen sus respuestas con `v2`, y generarlas pide el LLM. La regla 2 se cumplió con las 15 meta, justo en el 90 %.
- **Las respuestas que empiezan con «No lo sé…» pero siguen con otra cosa no se tocan,** por la igualdad estricta.

## Reproducir

```bash
docker compose -f docker-compose-dev.yml up -d embedder
python experiments/router-fallback-v1/run.py
```
