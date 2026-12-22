# Cómo corrigen inglés y francés y qué cambia en B3

[Guía](../README.es.md) · [25 reglas españolas](reglas.md) · [Diagnóstico inicial](auditoria_b3.md) · [Pruebas](../tests/test_robustez_b3.py)

## 1. Qué se publicó

Verificamos [Lighteval 0.13.0 de PyPI](https://pypi.org/project/lighteval/0.13.0/) y el checkout fijado en `b97a6533`. El [PR francés 505](https://github.com/huggingface/lighteval/pull/505) se fusionó el 23 de enero de 2025. En el paquete publicado, el [registro](https://github.com/huggingface/lighteval/blob/v0.13.0/src/lighteval/tasks/registry.py#L345) contiene `ifeval` por defecto. Con `load_multilingual=True` se añade `ifeval-fr`. Estas son las dos configuraciones oficiales de IFEval que encontramos en ese registro. Esto verifica disponibilidad del código y selección de las tareas. La disponibilidad de las filas depende además del Hub.

| Componente | Inglés | Francés |
|---|---|---|
| Configuración | [main.py](https://github.com/huggingface/lighteval/blob/v0.13.0/src/lighteval/tasks/tasks/ifeval/main.py), `ifeval` | [french.py](https://github.com/huggingface/lighteval/blob/v0.13.0/src/lighteval/tasks/multilingual/tasks/french.py#L81), `ifeval-fr` |
| Dataset y partición | [google/IFEval](https://huggingface.co/datasets/google/IFEval), `train` | [fr-gouv-coordination-ia/IFEval-fr](https://huggingface.co/datasets/fr-gouv-coordination-ia/IFEval-fr), `train` |
| Conversión a `Doc` | `ifeval_prompt` | `prompt_ifeval_fr` |
| Corrección nativa | `ifeval_metrics` | Importa el mismo objeto `ifeval_metrics` |
| Inspect AI | Declara `sample_fields`, `solver` y `scorer` | La configuración francesa omite esos campos |

Ambos formateadores copian `prompt` a `query` y guardan `instruction_id_list` y `kwargs` en `specific`. En ambos casos [IFEvalMetrics.compute](https://github.com/huggingface/lighteval/blob/v0.13.0/src/lighteval/tasks/tasks/ifeval/main.py#L89) toma cada identificador, busca su clase en [INSTRUCTION_DICT](https://github.com/huggingface/lighteval/blob/v0.13.0/src/lighteval/tasks/tasks/ifeval/instructions_registry.py#L40) y prepara una instancia con los valores verdaderos de `kwargs`. El nombre de la tarea no se usa para elegir el idioma de la clase.

Cada instancia corrige la respuesta original en estricto. En flexible, la misma instancia prueba hasta ocho variantes, incluida la original, y se detiene cuando pasa una. Para aprobar la consigna deben pasar todas las reglas en ese modo. Se comparten también los promedios por consigna y por instrucción. El [detalle de las variantes](compatibilidad.md) explica cuándo B3 tiene que reconstruir la instancia para imitar a A.

## 2. Qué implica compartir las 25 reglas

Con [comparar_en_fr.py](../comparar_en_fr.py) pasamos las mismas 541 filas de la [revisión inglesa](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) por ambas configuraciones. Se cubrieron las 834 apariciones de los 25 identificadores del registro con tres textos fijos por fila. Con semillas iguales coincidieron la consulta, los parámetros y las cuatro métricas en **1.623 de 1.623** comparaciones del paquete publicado.

Al consultar el dataset francés indicado en el código, el Hub respondió HTTP 401. Por eso esta prueba compara los dos correctores sobre entradas controladas. Queda por comprobar qué identificadores y parámetros contiene realmente el corpus francés. En particular, los ejemplos siguientes son pruebas de comportamiento, sin atribuir esas consignas al dataset francés.

| Regla y entrada de prueba | Resultado en las dos tareas | Motivo |
|---|---|---|
| `language:response_language` con `language="fr"` y una frase francesa en minúsculas | Pasa en ambos modos | La fila determina el idioma. |
| `change_case:english_lowercase` con esa misma frase | Falla en ambos modos | [La clase](https://github.com/huggingface/lighteval/blob/v0.13.0/src/lighteval/tasks/tasks/ifeval/instructions.py#L1399) exige minúsculas e inglés. |
| `detectable_format:constrained_response` | Pasa `My answer is yes.` y falla `Ma réponse est oui.` | [Las opciones](https://github.com/huggingface/lighteval/blob/v0.13.0/src/lighteval/tasks/tasks/ifeval/instructions.py#L345) son literales en inglés. |
| `detectable_format:json_format` con una introducción y un objeto JSON en la línea siguiente | Falla estricto, pasa flexible | Al quitar la primera línea queda un JSON válido. |

Para español el criterio de reutilización es la equivalencia con [EleutherAI en español](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual/instructions/es_instructions.py). [El registro de B3](../ifeval_es_b3.py#L20) mantiene 17 clases de B2 directamente, extiende dos y agrega seis. Por ejemplo, `es:change_case:spanish_lowercase` exige español y `es:detectable_format:constrained_response` busca `Sí.`, `No.` o `Quizás.`. Quitar el prefijo `es:` y delegar las 25 reglas al corrector inglés cambiaría el resultado.

## 3. Los tres problemas

### Idioma sin semilla

Inglés y francés llaman a [langdetect.detect](https://github.com/huggingface/lighteval/blob/v0.13.0/src/lighteval/tasks/tasks/ifeval/instructions.py#L175). La [semilla del pipeline](https://github.com/huggingface/lighteval/blob/v0.13.0/src/lighteval/pipeline.py#L253) para Python y NumPy no configura la fábrica de `langdetect`. En ambos idiomas, para `language="es"`, `la plaza` pasa con semilla 0 y falla con 1. Una excepción `LangDetectException` cuenta como éxito en la comprobación de idioma.

[B3](../instructions_es_b3.py#L24) usa la semilla explícita de `langdetect` cuando existe. Si falta, crea una fábrica privada con semilla 0 y un detector nuevo por texto. Se aplica al idioma de respuesta, las minúsculas, las mayúsculas y la selección del modelo de oraciones. No modifica la configuración de otras tareas. Una detección repetible todavía puede equivocarse, en especial en textos cortos.

En la fila 1019 con `la plaza` y sin semilla explícita, B3 discrepó consigo misma en 0 de 40 pares. En PyPI, A discrepó consigo misma en 20 de 40 y A con B3 en 39 de 40. Estos números pueden variar al repetir A. Para medir equivalencia se sincronizan las semillas de Python y del detector. Con 32 semillas en cada una de las filas 1019, 1122 y 1129 coincidieron los 96 pares. Las letras `#` y `!` siguen provocando sorteos de Python como en A.

### JSON muy anidado

[JsonFormat](https://github.com/huggingface/lighteval/blob/v0.13.0/src/lighteval/tasks/tasks/ifeval/instructions.py#L895) quita las cercas Markdown y ejecuta `json.loads`. Inglés, francés y A capturan `ValueError`. A 2.000 niveles, ambas tareas publicadas lanzaron `RecursionError`. La profundidad exacta depende de la pila.

[La subclase española](../instructions_es_b3.py#L49) primero llama a la clase original. Solo ante `RecursionError` quita las mismas cercas y lee todos los eventos con `ijson.basic_parse`. Esto valida también los cierres y el contenido sobrante sin construir un árbol ni aumentar el límite global. La ruta alternativa valida JSON estándar y puede rechazar extensiones de Python como `NaN`. La batería incluye objetos y listas válidos, truncados, con cierres incorrectos o con contenido sobrante.

En 100 profundidades de JSON válido sobre la fila 2395, B3 aprobó las 100. A aprobó 82 y lanzó una excepción en 18. En esos 18 casos B3 da una puntuación donde A se interrumpe.

### Parámetros incompletos

Inglés y francés descartan campos con valor falso y permiten que cada clase elija sus valores por defecto. Por ejemplo, sortean el idioma o el rótulo de sección ausente y rechazan un `prompt_to_repeat` vacío. Con `keyword="sol"`, frecuencia 2, texto `sol` y relación ausente, ambas tareas fallan con semilla 0 y pasan con 1. La lista inglesa empieza por `less than` y la española por `at least`. Con el mismo índice aleatorio se pueden elegir comparaciones opuestas.

[prepare_params](../instructions_es_b3.py#L220) conserva el orden de los sorteos, el vocabulario y los rangos de A. Cuando falta `language`, `section_spliter` o `prompt_to_repeat`, B3 informa qué campo necesita la regla. Los parámetros se preparan sobre una copia. B3 vuelve a preparar el corrector en flexible porque así trabaja A.

Las 204 comparaciones de frecuencia o longitud de los datos españoles traen su relación. Al borrarla en copias, las 204 coincidieron con A. En una prueba más amplia que incluye esas omisiones se quitó un campo activo por vez. De 892 casos, 806 dieron la misma puntuación y 86 fueron rechazados por ambos correctores (31 idiomas, 14 rótulos y 41 textos para repetir). El tipo de excepción puede diferir. Una fila sin instrucciones sigue siendo inválida en B3, aunque A acepte la lista vacía.

## 4. Repetir las pruebas en CPU

Los [resultados de desarrollo](resultados_robustez_b3.json) y los [del paquete publicado](resultados_robustez_pypi.json) incluyen versiones, huellas del corrector y resultados. En cada versión coincidieron las cuatro métricas de A y B3 en **5.410 pares**, diez textos por cada fila española con las semillas sincronizadas.

Con el entorno preparado y el dataset español en caché según el [README](../README.es.md), descargar la revisión inglesa y el paquete publicado en carpetas locales. El script valida el SHA-256 de las filas inglesas. Las pruebas usan texto escrito a mano.

```bash
source ./cpu.sh
curl -fsSL https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl -o .cache/en.jsonl
uv pip install --no-deps --target .cache/production lighteval==0.13.0
export HF_HUB_OFFLINE=1
python -m pytest -q
python auditar_b3.py --salida .cache/desarrollo.json
(
  export PYTHONPATH="$PWD/.cache/production:$PYTHONPATH"
  python comparar_en_fr.py
  python -m pytest -q tests/test_robustez_b3.py
  python auditar_b3.py --salida .cache/publicada.json
)
```

La carga del registro completo de la versión publicada requirió dependencias multilingües y una versión compatible de `huggingface-hub` para un evaluador ajeno a IFEval. Se aislaron en otro directorio. Para verificar la selección de las tareas sin modificar el entorno base se puede ejecutar el siguiente bloque.

```bash
uv pip install --target .cache/production-compat --no-deps \
  huggingface-hub==1.31.0 transformers==5.0.0 tokenizers==0.22.2 kernels==0.11.5 \
  stanza==1.15.1 pyvi==0.1.1 jieba==0.42.1 emoji==2.16.0 sklearn-crfsuite==0.5.0 \
  python-crfsuite==0.9.12 language-data==1.4.0 marisa-trie==1.4.2
PYTHONPATH="$PWD/.cache/production:$PWD/.cache/production-compat:$PYTHONPATH" python - <<'PY'
from lighteval.tasks.registry import Registry
for multi in (False, True):
    tasks = Registry.load_all_task_configs(load_multilingual=multi)
    print(multi, sorted(name for name in tasks if "ifeval" in name))
PY
```
