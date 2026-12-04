# Evidencia: la interfaz de scribe-lab

[← Volver al README](README.md) · [Laboratorio](LABORATORIO.md)

Capturas de la interfaz web usando el servicio: una conversación con los pasos del pipeline, la exploración de documentos y las preguntas clave.

## Conversación

Cada respuesta muestra sus pasos:

- la reescritura con el contexto del chat;
- la búsqueda híbrida, con los documentos recuperados;
- el reranking (omitido en esta configuración);
- el envío al modelo, con su latencia y sus tokens.

Debajo van las fuentes citadas.

<p align="center">
  <img src="docs/evidencia/scribe-conversacion-chat.jpeg" alt="Conversación con los pasos del pipeline y las fuentes citadas" width="820">
</p>

## Explorar documentos

Carpetas, los documentos con más actividad (usos, palabras y fragmentos usados) y los temas más buscados en los últimos 30 días.

<p align="center">
  <img src="docs/evidencia/scribe-explorar.jpeg" alt="Vista Explorar documentos con carpetas, documentos y temas" width="820">
</p>

## Documento y fragmentos

El documento con sus fragmentos más recuperados resaltados, y el mapa de los 123 chunks del documento, más intensos cuanto más se recuperan.

<table>
  <tr>
    <td width="50%"><img src="docs/evidencia/scribe-explorar-documento.jpeg" alt="Documento con los fragmentos más recuperados resaltados"></td>
    <td width="50%"><img src="docs/evidencia/scribe-explorar-fragmentos.jpeg" alt="Mapa de los chunks del documento según sus recuperaciones"></td>
  </tr>
  <tr>
    <td align="center"><sub>Top 10 de fragmentos sobre el documento</sub></td>
    <td align="center"><sub>Todos los fragmentos, con el seleccionado resaltado</sub></td>
  </tr>
</table>

## Preguntas clave

Preguntas sugeridas a partir de los fragmentos más consultados, y preguntas generadas para un documento elegido.

<p align="center">
  <img src="docs/evidencia/scribe-preguntas-clave.jpeg" alt="Preguntas clave sugeridas y generadas por documento" width="820">
</p>
