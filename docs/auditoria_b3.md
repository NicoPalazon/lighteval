# Auditoría de compatibilidad y robustez de B3

[Uso](../README.es.md) · [Catálogo de reglas](reglas.md) · [Compatibilidad con Lighteval](compatibilidad.md) · [Informe de la ejecución](resultados_auditoria_b3.json)

> **Informe histórico.** Los resultados de esta página corresponden a la implementación anterior. Consultá [los cambios y la verificación actual](robustez_b3.md) para repetir la auditoría con B3 actualizado. Para reproducir el diagnóstico original usá el commit `ecede10`.

**Conclusión original.** A y B3 coincidieron en las 5.410 comparaciones de la matriz con parámetros reales y semillas sincronizadas. Detectamos tres riesgos distintos al ampliar las pruebas. Un JSON extremo puede interrumpir B3 antes que A. La detección de idioma sin semilla puede producir puntuaciones distintas incluso al repetir A. Si se quita la relación de comparación, las dos implementaciones pueden elegir condiciones opuestas. Ninguna de las 204 instrucciones de recuento de la revisión fijada carece de esa relación.

Se auditó el código del commit local `f0b3816`, sin cambios en A, B3 ni Lighteval. El alcance es la corrección de textos fijos en CPU. Las pruebas no miden si un modelo entiende la consigna. La [revisión anterior](compatibilidad.md) cubre además la entrada nativa y el adaptador de Inspect AI.

## Repetir la auditoría

Con el entorno del [README](../README.es.md) instalado y el dataset en la caché, ejecutar desde la raíz del proyecto.

```bash
source ./cpu.sh
export HF_HUB_OFFLINE=1
python auditar_b3.py
python -m pytest -q tests/test_auditoria_b3.py
python -m pytest -q
```

La suite previa tenía 65 pruebas. La ejecución final completó 97 pruebas, incluidas 32 nuevas de auditoría. Hubo dos avisos de secuencias de escape en la documentación interna de las clases de EleutherAI.

El script escribe `.cache/auditoria_b3.json`. Usá `--salida otra_ruta.json` para guardar otra ejecución. `--solo matriz` sirve para las diez rondas del dataset y `--solo sondas` para reproducir los hallazgos de estrés, aleatoriedad y datos alterados. El script termina con error si la matriz registra diferencias, excepciones o desincronización de `random`. Las sondas deliberadamente prueban situaciones en las que esperamos observar fallos o diferencias. Se informan por separado. Una suite verde no borra esos hallazgos.

El [informe guardado](resultados_auditoria_b3.json) incluye versiones de Python, PyTorch de CPU, spaCy, los modelos y las librerías, revisión del dataset y huellas de los cuatro archivos instalados de EleutherAI que se utilizaron como referencia. Los resultados sin semilla y los umbrales de profundidad son observaciones de una ejecución. Pueden cambiar al repetirla.

## 1. Construir una comparación justa

[El programa](../auditar_b3.py#L48) exige PyTorch de CPU, activa `spacy.require_cpu()`, carga el corrector de referencia y verifica el tamaño de la revisión fijada. Usa las 541 claves originales, 834 instrucciones y 25 identificadores. Se comprueba además que todas las filas tienen instrucciones y que cada una tiene sus parámetros en la posición correspondiente.

Para cada entrada se ejecutan dos rutas de Lighteval con el mismo `ModelResponse` y sus propios formateadores. [A](../ifeval_es.py#L55) llama a `process_results` de EleutherAI y [B3](../ifeval_es_b3.py#L61) ejecuta las clases locales. Se comparan los cuatro resultados completos, incluidas las listas por instrucción en el orden original. Se distingue una excepción de un `False`. Antes de comparar se sincronizan `random` y `DetectorFactory.seed`. También se verifica el estado de `random` al terminar cada ruta.

## 2. Probar respuestas difíciles con las filas originales

[La matriz](../auditar_b3.py#L106) recorre cada consigna con diez entradas. Alterna el orden de las filas y la vía de entrada. En cinco rondas entrega `text` directamente. En las otras cinco pone un texto señuelo en `text` y dos opciones en `text_post_processed` para ejercitar la selección de `final_text[0]`. El registro del resultado conserva el recuento por identificador.

| Grupo | Casos probados |
|---|---|
| Espacios y caracteres invisibles | Blancos, tabulaciones, espacios no separables, BOM, caracteres de ancho cero y separadores Unicode. |
| Unicode | Mismo texto compuesto y descompuesto, con tildes, ñ, diéresis, emoji y coma decimal. |
| Segmentación | Enumeraciones, abreviaturas, horas, saltos CRLF, español, inglés y japonés. |
| Formato | Asteriscos, comillas, introducción, cierre, JSON con claves repetidas y cercas de código. |
| Combinación de reglas | Secciones, destacados, separadores, marcadores, posdatas y frases que terminan en punto. |

**Resultado.** Las cuatro métricas coincidieron en las 5.410 parejas de evaluaciones, que abarcan 8.340 apariciones de instrucciones por modo y por corrector. No hubo errores ni diferencias de estado aleatorio en esta matriz. Coincidir incluye la posibilidad de que ambos rechacen el mismo texto.

Para evitar que dos correctores que siempre rechazaran una instrucción pasaran inadvertidos, [las pruebas por regla](../tests/test_auditoria_b3.py#L93) aíslan parámetros reales de cada uno de los 25 identificadores. Para cada uno exigen un acierto y un fallo estrictos y comparan ocho transformaciones adicionales. Son 250 comparaciones, con posibles repeticiones si la transformación deja el texto igual.

## 3. Observar la evaluación flexible y los sorteos

La [traza de la fila 2395](../tests/test_auditoria_b3.py#L125) usa `sys.setprofile` para observar la entrada a `JsonFormat.check_following`. Restaura el perfil anterior al terminar. El texto contiene asteriscos, espacios internos, acentos y saltos CRLF. Se eligió un JSON inválido en todas las variantes para que ninguna aprobación interrumpiera el recorrido. En ambos correctores se observaron las nueve llamadas previstas, una estricta y ocho flexibles, con las mismas cadenas en el mismo orden.

[La prueba de orden](../tests/test_auditoria_b3.py#L162) evalúa ocho filas en tres órdenes con tres semillas. Se fija la semilla al inicio de cada recorrido, sin reiniciarla entre filas. Se comparan las salidas y el estado final. Esto permite detectar si B3 consume sorteos de más o de menos al construir las reglas que preceden a las filas 1122 y 1129.

La [prueba de sensibilidad](../auditar_b3.py#L204) recorre 32 semillas en cada una de las filas 1019, 1122 y 1129. A y B3 coinciden en los 96 pares sincronizados. Para las dos últimas filas se observa específicamente la regla de frecuencia de letra con `yyyyyy`. En cada una, 3 semillas producen aprobado estricto y fallo flexible, una produce fallo estricto y aprobado flexible y 28 fallan en ambos modos. La referencia vuelve a sortear la letra al preparar el segundo modo.

## 4. Investigar diferencias con entradas reales

### Idioma ambiguo y variación entre ejecuciones

La fila 1019 exige minúsculas en español. Se probó la respuesta `la plaza`. Al fijar `DetectorFactory.seed=0`, A y B3 aprueban en ambos modos. Con 1, ambos fallan. Entre las 32 semillas sincronizadas hubo 6 aprobaciones y 26 rechazos en cada implementación, siempre coincidentes.

[Con el detector sin semilla](../auditar_b3.py#L230) se hicieron 40 rondas de dos pares de evaluaciones. Se compara el primer resultado de A con el primero de B3 y, como control, se compara cada implementación consigo misma entre ambos pares. Basta con que cambie una de las cuatro métricas para contar una diferencia.

| Comparación | Resultados distintos en esta ejecución |
|---|---:|
| A frente a B3 | 19/40 |
| A frente a otra ejecución de A | 27/40 |
| B3 frente a otra ejecución de B3 | 19/40 |

Estas proporciones describen una frase corta seleccionada por su ambigüedad. No estiman la tasa de error del dataset. El control muestra que la variación también existe en A. Fijar solo `random.seed` no controla el detector. Para una comparación reproducible conviene registrar las dos semillas, el orden de las muestras y las versiones de las dependencias.

### JSON válido con anidamiento extremo

[La sonda de profundidad](../auditar_b3.py#L173) pasó a la fila 2395 el texto `"[" * n + "0" + "]" * n`. No cambió el límite de recursión de Python. Con un límite de 1.000 se probaron 100 profundidades, incluidos los controles de 1 y 64 y el intervalo de 904 a 1.001.

| Profundidad probada | A | B3 |
|---|---|---|
| 1, 64 y 904 a 981 | Aprueba | Aprueba |
| 982 y 983 | Aprueba | `RecursionError` |
| 984 a 1.001 | `RecursionError` | `RecursionError` |

Las dos clases llaman a `json.loads` y capturan `ValueError`. Un `RecursionError` sale de la evaluación sin devolver métricas. Al observar [la entrada al analizador](../auditar_b3.py#L145) con `[0]` se contaron 13 marcos de Python en A y 14 en B3 en ambos modos. La diferencia es compatible con el margen de pila disponible. El umbral varía con el intérprete y la ruta de llamada. En una prueba preliminar con menos funciones intermedias, las dos profundidades divergentes fueron 987 y 988.

**Impacto.** Un lote sin manejo de excepciones puede interrumpirse. No hay una nota de cero que se pueda promediar para esa muestra. La recomendación es comunicar la clave y el error en el ejecutor y acordar una política para estos casos antes de introducir cambios de puntuación. No se elevó el límite ni se cambió el corrector.

[Otros controles](../tests/test_auditoria_b3.py#L203) incluyen JSON de 128 niveles, claves repetidas, un entero de 5.000 dígitos, un carácter de control, BOM y una respuesta recuperable en flexible. También se comprobó el límite de longitud de spaCy con la fila 3442 y un texto de un carácter más que `max_length`. A y B3 lanzan el mismo `ValueError` con código `E088`. Es un límite común de ejecución.

## 5. Probar cambios de esquema en copias sintéticas

### Relaciones de comparación ausentes

La [sonda de relaciones](../auditar_b3.py#L244) toma las 204 apariciones originales de las cinco reglas que comparan frecuencias o longitudes. Todas contienen una relación explícita válida. Para cada una construye en memoria una consigna de una sola regla, borra únicamente `relation`, `let_relation` o `capital_relation` y puntúa el texto `0` con semilla 0. El dataset original permanece intacto.

| Regla | Diferencias al retirar la relación |
|---|---:|
| Frecuencia de palabra | 42/42 |
| Frecuencia de letra | 33/33 |
| Palabras en mayúsculas | 25/25 |
| Cantidad de oraciones | 51/52 |
| Cantidad de palabras | 52/52 |
| **Total sintético** | **203/204** |

Cuando falta la relación, [EleutherAI](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual/instructions/es_instructions.py#L33) sortea entre `("at least", "less than")`. B3 hereda el constructor de [Lighteval](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/tasks/tasks/ifeval/instructions.py#L38), que tiene las dos opciones en orden inverso. Con la misma semilla, el mismo índice elige condiciones opuestas.

Por ejemplo, al omitir `relation` en la regla de 300 palabras de la fila 1000, A acepta `0` como máximo de 300 y B3 lo rechaza por no alcanzar el mínimo de 300. El único empate se produce en la copia de la fila 3672, con una oración y límite 1, porque tanto `>=` como `<=` aceptan la igualdad. Si se cambia la revisión del dataset, conviene validar estos campos antes de empezar. No se detectó esta divergencia en los parámetros originales.

### Filas mal formadas

Se alteró una copia de la fila 1130 con respuesta `tt`. [Estos casos](../auditar_b3.py#L322) separan la validación de estructura de los errores de puntuación.

| Cambio | A | B3 |
|---|---|---|
| Ninguna instrucción ni parámetros | Consigna aprobada y listas vacías | `ValueError` |
| Menos parámetros que instrucciones | `IndexError` | `ValueError` |
| Un elemento adicional en `kwargs` | Ignora el sobrante y aprueba | `ValueError` |
| Identificador desconocido | `KeyError` | `ValueError` |

B3 valida que haya instrucciones, empareja por posición con `zip(..., strict=True)` y rechaza identificadores desconocidos. Conviene conservar estas comprobaciones y señalar la clave afectada si cambia el esquema. Las 541 filas reales están bien formadas.
