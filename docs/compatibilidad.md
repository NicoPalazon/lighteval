# Compatibilidad de B3 con el IFEval de Lighteval

[Uso](../README.es.md) · [Reglas](reglas.md) · [Pruebas ejecutables](../tests/test_b3_compat.py) · [IFEval original en b97a6533](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/tasks/tasks/ifeval/main.py)

El IFEval original registra una tarea generativa con dos vías de puntuación. Ambas reciben texto. Para verificar los formatos se usaron respuestas fijas en CPU. No se estimó el rendimiento de un modelo, ni se probaron proveedores de inferencia, plantillas de chat o hardware de aceleración.

| Vía | Entrada a la corrección | Salida | Verificación |
|---|---|---|---|
| Lighteval | `Doc` y `ModelResponse.final_text[0]` | Dos métricas de consigna y dos por instrucción | Comparación contra A en las 541 filas. Comparación adicional con el motor inglés en las 213 filas que solo contienen reglas comunes. |
| Inspect AI | `Sample` convertido a `TaskState` y `state.output.completion` | Dos valores enteros de consigna, con `accuracy` y `stderr` como métricas configuradas | Se compara cada una de las 541 muestras con la vía Lighteval. La fila 1040 recorre también el evaluador de Inspect AI con una respuesta predefinida. |

## Qué se comprueba

1. [Entrada](../tests/test_b3_compat.py#L49). Se prefiere `text_post_processed` si está presente y se toma la primera respuesta final, como en [ModelResponse](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/models/model_output.py#L142). No se mezclan varias generaciones. El corrector tampoco recorta por su cuenta etiquetas de razonamiento.
2. [Variantes](../tests/test_b3_compat.py#L34). B3 llama a `_preprocess_response` de Lighteval. La prueba fija el contenido y el orden de las ocho cadenas con asteriscos y varias líneas, además de las repeticiones y cadenas vacías cuando se recibe una única línea. [Detalle del algoritmo](reglas.md#cómo-se-combinan-los-resultados).
3. [Puntuación por muestra](../ifeval_es_b3.py#L61). Una respuesta en blanco falla. Con `<<Viaje>>` en la primera línea y `"Hola"` en la segunda, el título pasa en la original y las comillas pasan al quitar la primera línea. Por eso la lista estricta da `[True, False]` y la flexible da `[True, True]`.
4. [Agregación](../tests/test_b3_compat.py#L49). Al sumar una segunda consigna de una regla que pasa, el promedio estricto de consignas queda en 1/2 y el de instrucciones en 2/3. En flexible ambos quedan en 1. Se usan las funciones de agregación originales. B3 conserva los booleanos de A por consigna, equivalentes a los enteros 0 y 1 de Lighteval para estos promedios.
5. [Clases comunes](../tests/test_b3_compat.py#L100). Para contrastar con el corrector inglés se quita `es:` únicamente en las doce reglas compartidas. Se prueban tres respuestas en cada una de las 213 consignas compatibles, 639 comparaciones. La referencia para las otras trece reglas es el corrector español de EleutherAI.
6. [Inspect AI](../tests/test_b3_compat.py#L125). B3 reutiliza `record_to_sample` y la lista de pasos del IFEval inglés. [El adaptador español](../ifeval_es_b3.py#L83) llama al mismo `score_text` de B3 y devuelve los dos valores que admite esa vía. La prueba de extremo a extremo usa `mockllm/model` para entregar el texto escrito a mano sin inferencia.

## Diferencias y límites conocidos

- **Elección de letras.** El motor de Lighteval en [inglés y francés](robustez_b3.md) crea una instancia por instrucción y la conserva en ambos modos. A y B3 vuelven a crearla para el modo flexible. En las filas 1122 y 1129, `#` y `!` provocan un sorteo. En la regla aislada de la 1122, con semilla 0 y `yyyy`, el inglés pasa ambos modos. A y B3 pasan estricto y fallan flexible. Se conserva la semántica de A.
- **Registro de tareas externas.** El comando `lighteval tasks inspect` muestra la configuración de una tarea y sus muestras. Es distinto del motor Inspect AI. En esta versión la [CLI de ese motor](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/main_inspect.py#L438) crea el registro con `custom_tasks=None`. Usamos `get_inspect_ai_task` desde Python para probar el adaptador local.
- **Revisión del dataset.** La vía normal usa el commit fijado en la tarea. El [cargador de Inspect AI de Lighteval](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/main_inspect.py#L65) omite `hf_revision`. La prueba comprueba en orden los 541 textos, listas de instrucciones y parámetros contra la revisión fijada. Si cambia la versión que recibe Inspect AI, esa comprobación puede fallar antes de puntuar.

## Cómo repetir los controles

Desde la raíz del proyecto con el entorno y los datos preparados según el [README](../README.es.md).

```bash
source ./cpu.sh
HF_HUB_OFFLINE=1 python -m pytest -v tests/test_b3_compat.py
```

Para ejecutar solo el ejemplo de extremo a extremo en Inspect AI, agregá `-k inspect_ai_con_respuesta_fija`. El resultado esperado para la fila 1040 es `prompt_level_strict_acc=0` y `prompt_level_loose_acc=1`.
