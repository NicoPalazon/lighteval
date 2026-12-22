# IFEval en español · Tarea local para Lighteval

[English](README.md) · [Integración nativa en el fork](https://github.com/NicoPalazon/lighteval/tree/a46f1975df64ab7a004246277b14b67f9cccee08) · [Resultados de C4](docs/native-validation.md) · [Comparación de C5](docs/c5-validation.md) · [C6 con Qwen3-4B](docs/c6-validation.md)

La rama `codex/c4-validation` conserva el historial de los prototipos. La tarea nativa vive en `codex/ifeval-es`. En C4 volvimos a usar el verificador JSON compartido en la tarea nativa. Solo B3 mantiene la alternativa para JSON con anidamiento extremo. En C5 la tarea nativa usa la configuración de idioma de quien la ejecuta, igual que inglés y francés.

## C6 con respuestas de Qwen3-4B

Ejecutamos la tarea nativa en CUDA con el razonamiento extendido desactivado. Volvimos a corregir las mismas 541 respuestas en CPU con EleutherAI y la integración nativa. Al sincronizar las semillas y el orden, coincidieron las **2.750 decisiones** y las cuatro métricas. Las 20 respuestas que alcanzaron el límite de 1.280 tokens se incluyeron en los resultados.

| Aciertos de Qwen | Estricto | Flexible |
|---|---:|---:|
| Consignas completas | 409/541 (75,60 %) | 422/541 (78,00 %) |
| Instrucciones individuales | 692/834 (82,97 %) | 707/834 (84,77 %) |

Podés comprobar los totales con `python tests/test_c6_results.py` sin instalar dependencias ni usar GPU. El [CSV](docs/c6-decisions.csv) conserva el orden de las reglas de cada consigna. Cada `P` indica que la regla pasó y cada `F` indica que falló. El [informe de C6](docs/c6-validation.md) explica el caso 1129, los límites de la comparación y cómo repetirla. Los textos generados quedan en la caché local.

## Prototipos en CPU

Las cuatro tareas se cargan localmente mediante `--custom-tasks` y usan la misma revisión del dataset. Las pruebas emplean respuestas fijas en CPU.

| Tarea | Archivo | Quién corrige | Cobertura |
|---|---|---|---|
| `ifeval-es` (A) | [ifeval_es.py](ifeval_es.py) | EleutherAI | 541 consignas, 25 tipos de regla |
| `ifeval-es-b1` (B1) | [ifeval_es_b1.py](ifeval_es_b1.py) | Clases existentes de Lighteval | 213 consignas completas, 12 tipos de regla |
| `ifeval-es-b2` (B2) | [ifeval_es_b2.py](ifeval_es_b2.py) | Las 12 clases de B1 más [7 adaptaciones](instructions_es.py) | 365 consignas completas, 19 tipos de regla |
| `ifeval-es-b3` (B3) | [ifeval_es_b3.py](ifeval_es_b3.py) | 17 clases de B2, dos subclases y [6 reglas españolas](instructions_es_b3.py) | 541 consignas, 25 tipos de regla |

**B1 y B2 son subconjuntos de desarrollo.** Para comparar resultados agregados, cada par de tareas debe recibir las mismas consignas y respuestas. Ninguno de los dos subconjuntos representa el benchmark completo.

## Usar B3 en CPU

**Elegí B3 para corregir todo el dataset con código local.** A es la referencia de EleutherAI. [La guía de las 25 reglas](docs/reglas.md) explica los parámetros, las decisiones de implementación y los casos especiales. Las pruebas usan texto fijo y no miden la calidad de ningún modelo generativo.

### 1. Preparar el entorno

Trabajá en la raíz del proyecto. Si ya tenés el entorno instalado, pasá al paso 2. La instalación requiere Bash, Git, curl, tar, sha256sum, uv, acceso a Internet y el commit de Lighteval indicado en [versiones](#versiones-y-procedencia). Si ya tenés el clon, ejecutá solo el segundo comando con su ruta.

```bash
git clone https://github.com/huggingface/lighteval.git ../lighteval
bash preparar.sh ../lighteval
```

[preparar.sh](preparar.sh) instala una copia de Lighteval con `git archive` en un entorno propio. Los archivos temporales se guardan en `.cache/`. El instalador incluye las dependencias para comparar con A.

### 2. Verificar la tarea y corregir una respuesta

```bash
source ./cpu.sh
lighteval tasks inspect ifeval-es-b3 --custom-tasks ./ifeval_es_b3.py --num-samples 1
python ejemplo_b3.py 1040 $'Presentación\n"Samuel Gil. Experiencia en VENTAS."'
```

La primera inspección descarga el dataset. `cpu.sh` activa el entorno de CPU y agrega la carpeta del proyecto a `PYTHONPATH`. Repetí `source ./cpu.sh` en cada nueva terminal. [ejemplo_b3.py](ejemplo_b3.py) recibe la clave original de una consigna y el texto a corregir. Carga la tarea con `Registry`, busca la clave y entrega un `ModelResponse` a `apply_metric`. Fija semillas solo para el ejemplo.

Los parámetros de la fila 1040 exigen entre 1 y 10 palabras en mayúsculas y comillas dobles. Esta respuesta deja una introducción fuera de las comillas.

| Resultado esperado | Estricto | Flexible |
|---|---|---|
| Máximo de 10 palabras en mayúsculas | Pasa | Pasa |
| Mínimo de 1 palabra en mayúsculas | Pasa | Pasa |
| Comillas dobles | Falla | Pasa |
| Consigna completa | Falla | Pasa |

Al quitar la primera línea queda el texto entre comillas. Cada `inst_level_*_acc` conserva los resultados por instrucción en el orden del dataset. Cada `prompt_level_*_acc` comprueba si pasaron todas. En el promedio final cada consigna pesa una vez a nivel de consigna y cada aparición pesa una vez a nivel de instrucción.

### 3. Verificar las reglas y comparar contra A

```bash
python -m pytest -q tests/test_b3_rules.py
python -m pytest -q -s tests/test_b3_vs_a.py
python -m pytest -q tests/test_b3_compat.py
# Después de descargar el dataset se puede trabajar sin conexión.
HF_HUB_OFFLINE=1 python -m pytest -q
```

[B3](ifeval_es_b3.py) conserva el formateador y las agregaciones de B2. Quita el filtro de filas y delega 17 correctores en B2. Extiende los de idioma y JSON para estabilizar la detección y validar JSON muy profundo. Cada ID desconocido produce un error. Las seis clases nuevas están en [instructions_es_b3.py](instructions_es_b3.py). B3 funciona sin importar `lm_eval`. La comparación contra A sí lo importa.

| Recorrido de [test_b3_vs_a.py](tests/test_b3_vs_a.py) | Comparaciones |
|---|---:|
| 205 apariciones de las seis reglas nuevas, seis textos por aparición | 1.230 |
| Las 541 consignas completas con tres textos por consigna, 834 instrucciones por recorrido | 1.623 |
| Dos límites y comillas en la fila 1040 | 5 |
| Total de comparaciones de las cuatro métricas contra A | 2.858 |

Las 2.858 comparaciones coincidieron en las versiones fijadas. También se compararon las cuatro agregaciones y el estado aleatorio posterior a cada lote. Son controles de equivalencia para esos textos. Las semillas se sincronizan en las pruebas porque tanto la detección de idiomas como algunas reglas pueden variar.

[Compatibilidad con Lighteval e Inspect AI](docs/compatibilidad.md) documenta las ocho variantes, el texto posprocesado, las agregaciones y las limitaciones de la CLI de Inspect AI para tareas personalizadas.

### Auditoría de robustez

[Comparación con inglés y francés y resultados de B3](docs/robustez_b3.md) · [Desarrollo](docs/resultados_robustez_b3.json) · [PyPI 0.13.0](docs/resultados_robustez_pypi.json) · [Diagnóstico inicial](docs/auditoria_b3.md)

Las 5.410 comparaciones con semillas sincronizadas coincidieron en ambas versiones. B3 aplica una semilla local al detector si falta, valida JSON extremo con `ijson` cuando se agota la recursión y prepara los parámetros incompletos según A. Para comparar puntuaciones con A hay que fijar las mismas semillas en ambos correctores. A puede variar sin semilla y lanzar una excepción con JSON muy anidado.

```bash
HF_HUB_OFFLINE=1 python auditar_b3.py
HF_HUB_OFFLINE=1 python -m pytest -q tests/test_auditoria_b3.py tests/test_robustez_b3.py
```

### Qué necesita spaCy

B3 carga los modelos al primer uso y los conserva en memoria durante el proceso. `number_words` y `capital_word_frequency` usan `es_core_news_sm`. `number_sentences` usa ese mismo modelo si detecta español o falla la detección y `xx_sent_ud_sm` para otros idiomas. Las 22 reglas restantes funcionan sin cargar modelos de spaCy. La referencia A también importa `ca_core_news_sm` por cómo inicializa su registro multilingüe.

Si aparece un error al cargar el corrector, comprobá la instalación en el entorno activo. Para validar A, incluí también `ca_core_news_sm` en la lista.

```bash
python - <<'PY'
import spacy, torch
assert torch.version.cuda is None
spacy.require_cpu()
for name in ("es_core_news_sm", "xx_sent_ud_sm"):
    print(name, spacy.load(name).meta["version"])
PY
```

Si falta un modelo, repetí `bash preparar.sh ../lighteval` con la ruta correcta. Una dependencia ausente interrumpe la ejecución. Nunca se registra como un fallo de la respuesta.

## Inspeccionar A, B1 y B2

Desde esta carpeta, con el entorno ya instalado, ejecutá lo siguiente en Bash.

```bash
source ./cpu.sh
lighteval tasks inspect ifeval-es-b2 --custom-tasks ./ifeval_es_b2.py --num-samples 1
python -m pytest -q -s tests/test_b2_rules.py tests/test_b2_vs_a.py
lighteval tasks inspect ifeval-es-b1 --custom-tasks ./ifeval_es_b1.py --num-samples 1
python -m pytest -v tests/test_b1.py
python -m pytest -q -s tests/test_b1_vs_a.py
```

El script `cpu.sh` agrega este directorio a `PYTHONPATH` para que la CLI pueda importar los módulos de B2. También podés inspeccionar A y ejecutar todas las pruebas del proyecto.

```bash
lighteval tasks inspect ifeval-es --custom-tasks ./ifeval_es.py --num-samples 1
python -m pytest -q -s
```

La primera inspección descarga el dataset. Después podés repetir las pruebas con `HF_HUB_OFFLINE=1 python -m pytest -q -s`. Para ver la configuración en esta versión de Lighteval, usá el volcado del registro.

```bash
lighteval tasks dump --custom-tasks ./ifeval_es.py | python -c '
import json, sys
for module in json.load(sys.stdin):
    for task in module["tasks"]:
        if task["name"] == "ifeval-es":
            print(json.dumps(task, indent=2, ensure_ascii=False))'
```

En el commit probado, `tasks list` muestra cero tareas incluso con el registro cargado y `inspect --show-config` falla al llamar a `str(self, lite)`. El segundo error también se reproduce con la tarea inglesa. La inspección sin esa opción funciona.

## Cómo funciona A

1. [Registro](ifeval_es.py#L69). El cargador de tareas personalizadas de Lighteval lee `TASKS_TABLE`. La configuración selecciona `test`, cero ejemplos previos y un máximo de 1280 tokens. Para futuras comparaciones con generación, configurá también el motor sin muestreo y verificá la plantilla de chat.
2. [Preparación de la consigna](ifeval_es.py#L31). El formateador de IFEval crea un `Doc`. Guardamos también `key` porque el identificador interno de Lighteval es el índice de fila y puede ser distinto.
3. [Corrección](ifeval_es.py#L52). La métrica recibe `Doc` y `ModelResponse`, reconstruye los cuatro campos originales y llama a `process_results` con el primer texto final. La importación se difiere hasta la primera corrección.
4. [Agregación](ifeval_es.py#L67). `replace` crea una métrica aparte. Conservamos el promedio de consignas y el promedio sobre las listas aplanadas de reglas, en ambos modos.

## Las siete pruebas de A

[Las pruebas](tests/test_ifeval_es.py) usan el registro real, `get_docs`, `ModelResponse`, `apply_metric` y `task.aggregation()`.

- Comprueban el registro, las 541 filas, las 834 instrucciones y los 25 identificadores.
- Para la consigna 2395, las tres respuestas guardadas en [referencia.json](tests/referencia.json) tienen resultados esperados fijos, obtenidos antes de la integración. El orden de las reglas es JSON válido y ausencia de palabras prohibidas.

| Respuesta | Estricto | Flexible |
|---|---|---|
| Correcta | Sí, sí | Sí, sí |
| Palabra prohibida | Sí, no | Sí, no |
| Línea extra | No, sí | Sí, sí |

- Los promedios de esos tres ejemplos de prueba son 1/3 y 2/3 por consigna, 4/6 y 5/6 por regla, en estricto y flexible respectivamente. No describen el rendimiento de un modelo.
- La consigna 102 distingue viñetas con asterisco y guion. La 1609 exige que el primer párrafo empiece con «fin de semana» y que la respuesta esté entre comillas.
- El último test compara cada fila original con el camino a través de Lighteval, usando el mismo texto de prueba y las mismas semillas en ambas rutas. Las dos rutas de A llaman al mismo corrector. Esta prueba detecta errores en el paso de datos y en la selección del texto final.

## Cómo funciona B1

1. [El registro](ifeval_es_b1.py#L32) asocia cada identificador español con la clase existente. Por ejemplo, `es:detectable_format:json_format` apunta directamente a `common.JsonFormat`. El registro inglés permanece intacto.
2. [El filtro](ifeval_es_b1.py#L48) admite una consigna solo si puede corregir todas sus reglas. La fila 2395 entra porque usa JSON y palabras prohibidas. La 1609 queda afuera porque, aunque B1 reconoce las comillas, le falta la regla sobre el comienzo del párrafo. Si una regla pendiente llega al corrector, este informa el ID y detiene la evaluación.
3. [El formateador](ifeval_es_b1.py#L54) preserva la clave original. Al filtrar cambian los índices, así que las pruebas emparejan documentos por `key`.
4. [La corrección](ifeval_es_b1.py#L60) empareja los identificadores y sus parámetros por posición, crea el corrector y llama a `check_following`. Primero evalúa el texto original y después crea instancias nuevas para probar las ocho variantes de Lighteval. Cada regla puede pasar con una variante distinta. Los textos en blanco siempre fallan.
5. [La configuración](ifeval_es_b1.py#L92) mantiene las cuatro agregaciones de IFEval. El cálculo por respuesta es local y no llama a EleutherAI.

## Cómo se comprueba B1

[Pruebas propias](tests/test_b1.py). Hay un caso parametrizado por regla, con respuestas que cumplen, fallan o están en blanco. Se comprueba también la identidad de cada clase, el filtro, el rechazo de reglas fuera del registro, las variantes flexibles y los tres resultados fijos de la consigna 2395 con sus agregaciones.

[Comparación contra A](tests/test_b1_vs_a.py). Para cada caso se prueban seis textos. Se construye un acierto y un fallo para la regla elegida, se añaden variantes con introducción, cierre y asteriscos, y se prueba una respuesta en blanco. Cuando hay varias reglas, la primera guía la construcción de los textos y se comparan los resultados de todas en el orden original.

| Recorrido | Casos | Comparaciones de las cuatro métricas |
|---|---:|---:|
| Cada aparición de las 12 reglas con sus parámetros reales | 430 | 2.580 |
| Cada consigna completa del subconjunto | 213 | 1.278 |

Las 213 consignas contienen 283 instrucciones. Las otras 147 apariciones de reglas compatibles están en 127 consignas mixtas y solo se prueban individualmente. A y B1 coincidieron en los textos probados. No se generaron respuestas con un modelo.

## Cómo funciona B2

1. [El registro](ifeval_es_b2.py#L14) combina una copia de las doce entradas de B1 con siete subclases. El filtro exige que todas las reglas estén disponibles. La fila 1129 entra con frecuencia de letra y repetición de la consigna. La 1122 queda afuera porque pide también minúsculas en español.
2. [La configuración](ifeval_es_b2.py#L84) usa `dataclasses.replace` para conservar el dataset, el formateador y las agregaciones de B1. Cambian el nombre, el filtro y el cálculo por muestra. B2 usa `iso639-lang` del entorno existente. EleutherAI solo se necesita para A y para las comparaciones.
3. [La corrección](ifeval_es_b2.py#L55) crea una instancia por regla y por modo. En estricto usa el texto original. En flexible usa las ocho variantes de `_preprocess_response` de Lighteval. Cada regla aprueba si alguna variante con contenido la cumple. La consigna aprueba si pasan todas las reglas, aunque usen variantes distintas.

### Las siete adaptaciones

Cada clase hereda de la clase equivalente de Lighteval. `build_description` prepara los parámetros y `check_following` comprueba el texto. La consigna siempre se lee del dataset. Las descripciones de las clases nunca sustituyen la consigna.

| Regla | Qué cambia para reproducir A | Apariciones | Comparaciones |
|---|---|---:|---:|
| [Frecuencia de palabra](instructions_es.py#L25) | Busca el patrón sin distinguir mayúsculas, incluso dentro de otra palabra. `less than` admite igualdad. | 42 | 336 |
| [Frecuencia de letra](instructions_es.py#L32) | Conserva la preparación de la letra y aplica el mismo límite inclusivo. | 33 | 264 |
| [Idioma](instructions_es.py#L39) | Prepara los 24 códigos con ISO 639. Conserva el detector de Lighteval y la aprobación si falla la detección. | 31 | 248 |
| [Viñetas](instructions_es.py#L46) | Solo cuenta las viñetas con asterisco que reconoce el patrón de A. | 31 | 248 |
| [Respuesta restringida](instructions_es.py#L52) | Cambia las opciones a `Sí.`, `No.` y `Quizás.`. Alcanza con que una aparezca en el texto con esa puntuación. | 10 | 80 |
| [Posdata](instructions_es.py#L58) | Para `P.D.` exige puntos literales y permite un espacio entre las iniciales. Usa la comprobación común para los otros marcadores del dataset. | 26 | 208 |
| [Frase final](instructions_es.py#L73) | Ignora un único punto final de la respuesta. Mantiene los puntos de la frase requerida. | 26 | 208 |

En la fila 1705 se pide la frase «Espero que esté de acuerdo conmigo.». A quita el punto de la respuesta antes de comparar. Por eso la regla falla con un punto y pasa con dos. [Las pruebas fijas](tests/test_b2_rules.py) conservan este caso y los límites de las demás reglas.

### Cómo se comprueba B2

[Las pruebas contra A](tests/test_b2_vs_a.py) usan ocho textos por caso. Hay cuatro controles, una introducción, un cierre, una versión con asteriscos y una respuesta en blanco. Cada texto pasa por los dos modos. Los ocho textos de prueba son independientes de las ocho variantes que se crean internamente en modo flexible.

- Se aíslan las 199 apariciones de las reglas nuevas en las 541 filas, conservando los parámetros originales. Las 1.592 comparaciones de las cuatro métricas coincidieron.
- Se emparejan las 365 consignas completas por clave, incluidas las 213 de B1. Las 2.920 comparaciones coincidieron, también en las listas por instrucción. Se verifican las cuatro agregaciones sobre los mismos valores. Hay 510 instrucciones en estas consignas.
- Las filas 1122 y 1129 reciben seis comparaciones adicionales, con tres semillas por fila. Al recibir `#` o `!`, A sortea una letra por modo. Con la semilla 0, las respuestas `yyyy` e `yyyyyy` pasan la regla aislada en estricto y fallan en flexible. [La preparación del corrector](ifeval_es_b2.py#L39) reproduce también los sorteos de relación que A realiza al preparar marcadores, destacados y secciones. De otro modo cambiaría la letra seleccionada en una fila posterior. Las pruebas sincronizan el estado aleatorio, comprueban el estado posterior y fijan la semilla de `langdetect` solo durante la comparación.

[Ejemplo con las dos reglas de la fila 1705](tests/test_b2_vs_a.py#L204). Se comparan tres finales del mismo correo. Cada par de resultados indica si pasan la posdata y la frase final, en ese orden.

| Final del correo | Estricto | Flexible |
|---|---|---|
| `P.P.D. Espero que esté de acuerdo conmigo.` | Sí, no | Sí, no |
| `P.P.D. Espero que esté de acuerdo conmigo..` | Sí, sí | Sí, sí |
| El final anterior seguido de una línea adicional `Fin` | Sí, no | Sí, sí |

B3 incorpora las 176 consignas que quedaban fuera de B2. [Ver las seis reglas y sus motivos](docs/reglas.md#b3--6-reglas-205-apariciones).

## Versiones y procedencia

- [Lighteval b97a6533](https://github.com/huggingface/lighteval/tree/b97a6533bec22c4184b88526366fdf5d73d502c9), Python 3.11.15 y PyTorch 2.10.0+cpu.
- [BSC-LT/IFEval_es](https://huggingface.co/datasets/BSC-LT/IFEval_es/tree/9d595fc42ac6df86998633aaa79c2ab17dfb1851), Barcelona Supercomputing Center, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se conserva la consigna original en la referencia y se agregan respuestas manuales.
- [EleutherAI 65a25f43](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual). La referencia se obtuvo con ese commit de desarrollo. En A se instala lm-eval 0.4.13 y se verificó que los diez archivos multilingües coinciden byte a byte.
- spaCy 3.8.21 con es_core_news_sm, ca_core_news_sm y xx_sent_ud_sm 3.8.0. El registro de EleutherAI importa español y catalán. Los tres paquetes son necesarios aunque se elija solo español.
