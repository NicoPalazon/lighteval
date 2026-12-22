# Las 25 reglas de IFEval en español

[Guía de uso](../README.es.md) · [Registro completo](../ifeval_es_b3.py) · [Referencia española](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual/instructions/es_instructions.py)

Cada fila de `BSC-LT/IFEval_es` contiene una consigna (`prompt`), una clave (`key`) y dos listas paralelas. El elemento `i` de `instruction_id_list` selecciona una clase y el de `kwargs` aporta sus parámetros. La descripción que devuelve `build_description` sirve para preparar el corrector. El texto que recibe el modelo sigue siendo el `prompt` original. Si una regla aparece dos veces, se puntúan las dos apariciones por separado.

Estas fichas describen lo que el código comprueba en la revisión fijada. Una consigna puede pedir también una respuesta útil, correcta o con determinado tono. IFEval solo mide las restricciones registradas. Los ejemplos ilustran una regla aislada en modo estricto, salvo indicación en contrario.

**Cambios en la tarea completa.** Las secciones B1 y B2 explican el origen de las clases. B3 conserva 17 directamente, extiende [idioma](../instructions_es_b3.py#L44) y [JSON](../instructions_es_b3.py#L49) y añade las seis últimas. Cuando falta la semilla de idioma, usa 0 en una fábrica propia para las cuatro reglas que detectan el idioma. Si el analizador de JSON agota la recursión, valida el documento por eventos. [La preparación de parámetros](../instructions_es_b3.py#L220) conserva los sorteos españoles de A. Ver [comparación con inglés y francés](robustez_b3.md).

## B1 · 12 clases reutilizadas, 430 apariciones

El [registro de B1](../ifeval_es_b1.py#L32) apunta directamente a las [clases originales de Lighteval](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/tasks/tasks/ifeval/instructions.py). Ninguna de estas reglas requiere spaCy. [Pruebas por regla](../tests/test_b1.py) · [Comparaciones con A](../tests/test_b1_vs_a.py).

| Identificador y apariciones | Qué comprueba y por qué se reutiliza | Ejemplo |
|---|---|---|
| `es:keywords:existence` · 39 | Busca todos los patrones de `keywords` sin distinguir mayúsculas. La búsqueda en ambos correctores admite coincidencias dentro de otra palabra. | Para `sol` sirve `Soles`. |
| `es:keywords:forbidden_words` · 49 | Rechaza cualquier patrón de `forbidden_words` entre límites de palabra, sin distinguir mayúsculas. Se conservan esos límites para evitar rechazar fragmentos. | Si se prohíbe `mar`, falla `Mar` y pasa `martes`. |
| `es:length_constraints:number_paragraphs` · 27 | Exige exactamente `num_paragraphs` bloques separados por tres asteriscos. Ambos descartan vacíos en los extremos y rechazan un vacío interior. | Para dos, `Uno***Dos`. |
| `es:detectable_content:number_placeholders` · 27 | Cuenta pares de corchetes en una misma línea y exige al menos `num_placeholders`. Los nombres internos son libres. | `[nombre] [fecha]` suma dos. |
| `es:detectable_format:number_highlighted_sections` · 48 | Los dos patrones reconocen fragmentos con uno o dos asteriscos por lado. Deben tener contenido y alcanzar `num_highlights`. | `*sol* y **luna**` suma dos. |
| `es:detectable_format:multiple_sections` · 14 | Cuenta coincidencias del rótulo `section_spliter` seguido de un número. El dataset proporciona el rótulo en español, por eso funciona la clase común. Exige al menos `num_sections`. | `PÁRRAFO 1` y `PÁRRAFO 2`. |
| `es:detectable_format:json_format` · 17 | Ambos quitan cercas de código admitidas e intentan leer el contenido con `json.loads`. No se comprueba un esquema. | Pasa `{"dato": 1}`, falla `{"dato":}`. |
| `es:detectable_format:title` · 37 | Busca un título con contenido en la misma línea entre dobles signos angulares. La sintaxis es independiente del idioma. | Pasa `<<La plaza>>`, falla `<<  >>`. |
| `es:combination:two_responses` · 24 | Divide por seis asteriscos y exige exactamente dos bloques distintos después de recortar espacios. Los dos correctores rechazan vacíos interiores. | Pasa `Uno******Dos`, falla `Uno******Uno`. |
| `es:combination:repeat_prompt` · 41 | El texto debe empezar con `prompt_to_repeat`. La comparación común recorta extremos e ignora mayúsculas. El parámetro determina el prefijo y puede diferir de la consigna completa. | Para `El río` pasa `EL RÍO crece`. |
| `es:punctuation:no_comma` · 66 | Rechaza la coma literal en cualquier posición. La misma expresión regular sirve en español. | Pasa `Hola mundo`, falla `Hola, mundo`. |
| `es:startend:quotation` · 41 | Tras recortar espacios exige comillas dobles rectas en ambos extremos. El carácter exigido es idéntico en ambos correctores. | Pasa `"Hola"`, falla `«Hola»`. |

**Aleatoriedad compartida.** A sortea una relación al preparar marcadores, destacados y secciones si falta el parámetro. Siempre puntúa esas tres reglas con `>=`. [B2 reproduce ese sorteo](../ifeval_es_b2.py#L39) para que las elecciones posteriores coincidan con A al partir del mismo estado aleatorio.

## B2 · 7 adaptaciones, 199 apariciones

[Clases de B2](../instructions_es.py) · [Pruebas fijas](../tests/test_b2_rules.py) · [Comparaciones con A](../tests/test_b2_vs_a.py). Estas siete reglas tampoco usan spaCy.

| Identificador y apariciones | Qué cambia y por qué | Ejemplo |
|---|---|---|
| [`es:keywords:frequency`](../instructions_es.py#L25) · 42 | Cuenta coincidencias del patrón `keyword` sin distinguir mayúsculas. A incluye la igualdad con `less than`, por eso usa `<=`. | Con límite 2, `sol SOLES` suma dos y pasa. |
| [`es:keywords:letter_frequency`](../instructions_es.py#L32) · 33 | Cuenta la letra en minúsculas y usa el mismo límite inclusivo. Hereda la elección aleatoria de una letra ASCII para parámetros no válidos como `#` y `!`. | En la fila 1130, `tT` cumple el máximo de dos. |
| [`es:language:response_language`](../instructions_es.py#L39) · 31 | ISO 639 permite preparar los 24 códigos pedidos, incluidos los ausentes del diccionario inglés. Se conserva `langdetect` y la aceptación si lanza su excepción de detección. | La fila 1259 pide `ca`. Poder preparar un código no garantiza que el detector identifique el idioma. |
| [`es:detectable_format:number_bullet_lists`](../instructions_es.py#L46) · 31 | El patrón español exige exactamente `num_bullets` viñetas con asterisco simple. El inglés también cuenta guiones. | En la fila 102 pasan tres líneas con `* ` y fallan tres con `- `. |
| [`es:detectable_format:constrained_response`](../instructions_es.py#L52) · 10 | Cambian las opciones a `Sí.`, `No.` y `Quizás.`. Se conserva la búsqueda de una opción dentro del texto con puntuación y mayúsculas exactas. | Pasa `Digo que Sí.`, falla `Sí`. |
| [`es:detectable_content:postscript`](../instructions_es.py#L58) · 26 | Para `P.D.` exige puntos literales y permite un espacio intermedio. Los demás marcadores del dataset usan el patrón común. El patrón busca una coincidencia y puede encontrarla antes de la última línea. | Para `P.D.` pasa `p. D. Hasta pronto` y falla `pXdX`. |
| [`es:startend:end_checker`](../instructions_es.py#L73) · 26 | Recorta espacios y comillas rectas, pasa a minúsculas y quita un solo punto final de la respuesta. Conserva la puntuación exigida por `end_phrase`. | En la fila 1705, si la frase ya termina en punto, hace falta otro punto para que pase. |

## B3 · 6 reglas, 205 apariciones

[Clases de B3](../instructions_es_b3.py) · [Pruebas fijas](../tests/test_b3_rules.py) · [Comparaciones con A](../tests/test_b3_vs_a.py) · [Utilidades lingüísticas de referencia](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual/instruction_utils/es_instructions_util.py).

### 20. Minúsculas en español · 39 apariciones

[`es:change_case:spanish_lowercase`](../instructions_es_b3.py#L78) usa `str.islower()` y, si se cumple, pide a `langdetect` que identifique español. La clase inglesa exige inglés. Las cifras y los signos pueden acompañar a las letras. `12345` a solas falla porque le faltan letras con distinción de mayúsculas. En la fila 1019 se puede probar `¿por qué llevan los chicos pistolas de juguete y cláxones?`. No requiere spaCy.

### 21. Mayúsculas en español · 25 apariciones

[`es:change_case:spanish_capital`](../instructions_es_b3.py#L86) descompone caracteres con Unicode NFKD, omite marcas combinantes y verifica que cada letra sea mayúscula. Para detectar español emplea el original convertido a minúsculas. Así conserva las tildes y la ñ para `langdetect`. Por ejemplo, `MAÑANA IREMOS A LA PLAZA CON LOS NIÑOS.` No requiere spaCy.

En ambas reglas se acepta la comprobación de idioma ante `LangDetectException`. Esto explica una asimetría de A. En mayúsculas, `12345` pasa porque no hay ninguna letra que incumpla la condición y luego falla la detección. Una respuesta en blanco siempre falla antes de comprobar la regla.

### 22. Comienzo del párrafo indicado · 12 apariciones

[`es:length_constraints:nth_paragraph_first_word`](../instructions_es_b3.py#L104) hereda la lectura de `num_paragraphs`, `nth_paragraph` y `first_word`. Divide por `\n\n`, cuenta bloques con contenido y selecciona por posición desde 1 en la lista original. Elimina la puntuación ASCII de las primeras palabras de la respuesta y compara en minúsculas. Los signos `¿` y `¡` quedan fuera de la puntuación ASCII.

La clase inglesa compara solo la primera palabra. La fila 1609 exige cuatro párrafos y el inicio `fin de semana` en el primero. La 181 exige `El Presidente` en el segundo. Python basta para ambas. Esta regla usa un separador diferente de los tres asteriscos de `number_paragraphs`.

### 23. Cantidad de palabras · 52 apariciones

[`es:length_constraints:number_words`](../instructions_es_b3.py#L154) quita enumeradores de principio de línea como `1.`, `-` o `*`, cambia saltos de línea por espacios y procesa el texto con `es_core_news_sm`. Cuenta cada token que no sea puntuación. Dividir por espacios cambiaría la cuenta de algunas respuestas. Por ejemplo, en `¡Hola,   mundo! 2026` spaCy devuelve cuatro tokens tras descartar puntuación, incluidos el espacio adicional y el número.

La fila 3442 tiene `num_words=20` y `relation="less than"`. A acepta 20. Para pasar la consigna completa hace falta también un título.

### 24. Frecuencia de palabras en mayúsculas · 25 apariciones

[`es:change_case:capital_word_frequency`](../instructions_es_b3.py#L161) procesa la respuesta original con `es_core_news_sm`, descarta puntuación y cuenta los tokens para los que `isupper()` da verdadero. Usa la segmentación de la referencia española en lugar de la tokenización inglesa de Lighteval. `¡ÁRBOL! ¿NIÑOS? 123` suma dos.

La fila 1040 tiene dos apariciones con distintos límites, una con máximo inclusivo 10 y otra con mínimo 1. Además exige comillas. Hay que conservar el orden de los tres resultados, incluso cuando se repite un identificador.

### 25. Cantidad de oraciones · 52 apariciones

[`es:length_constraints:number_sentences`](../instructions_es_b3.py#L168) detecta el idioma del texto original en minúsculas. Usa `es_core_news_sm` si detecta español o si la detección falla. Para cualquier otro idioma usa `xx_sent_ud_sm`. Quita los mismos enumeradores que al contar palabras, conserva los saltos de línea y cuenta los segmentos de `doc.sents`. Contar puntos daría resultados diferentes con abreviaturas o preguntas.

Las tres reglas de recuento de B3 comparten [la comparación de B2](../instructions_es.py#L16). `at least` equivale a `>=` y `less than` a `<=`. La regla lee los parámetros de la fila aunque la redacción de la consigna sugiera otro límite.

## Cómo se combinan los resultados

En estricto cada regla recibe la respuesta original. En flexible se prueban la original, la versión sin asteriscos, tres recortes de líneas (primera, última y ambas) y esos tres recortes sin asteriscos. Los recortes se hacen con `split("\n")`, se recomponen con `"\n"` y se recortan los espacios de los extremos. Puede haber variantes repetidas o vacías.

Cada instrucción aprueba con alguna variante con contenido (`any`). La consigna aprueba si pasan todas las instrucciones (`all`), aunque hayan usado variantes distintas. A y B3 vuelven a preparar las reglas para el modo flexible. En las filas 1122 y 1129 esto puede cambiar la letra sorteada y hacer que una regla pase en estricto y falle en flexible.
