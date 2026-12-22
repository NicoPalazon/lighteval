# C1 · IFEval en español para Lighteval

**Diseño original de C1.** En C4 la tarea nativa reutiliza el verificador JSON común. La propuesta de agregar `ijson` al paquete quedó descartada. La implementación posterior está en el [fork](https://github.com/NicoPalazon/lighteval/tree/8cd2ecc58449d9b676a7fac761b094e798afa7ed). Ver [resultados de C4](native-validation.md). Base verificada en [Lighteval b97a6533](https://github.com/huggingface/lighteval/tree/b97a6533bec22c4184b88526366fdf5d73d502c9), B3 local `4afa946` y [EleutherAI 65a25f43](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual).

**Objetivo** · Elegir `ifeval-es` desde el registro multilingüe, conservar las 541 consignas de [BSC-LT/IFEval_es](https://huggingface.co/datasets/BSC-LT/IFEval_es/tree/9d595fc42ac6df86998633aaa79c2ab17dfb1851) y comprobar la corrección contra A. A y B3 quedan como controles externos al paquete.

## 1. Qué aprendimos de otras contribuciones

| Antecedente | Decisión para español |
|---|---|
| [Francés, PR 505 fusionado](https://github.com/huggingface/lighteval/pull/505#discussion_r1924874919) | En la revisión pidieron importar componentes existentes. Reutilizar el formateador, las variantes y los promedios de IFEval. [La incidencia 1406](https://github.com/huggingface/lighteval/issues/1406) también advierte sobre el dataset francés. Probar el registro y la carga de datos por separado. |
| [Organización por tarea, PR 1059 fusionado](https://github.com/huggingface/lighteval/pull/1059) | Un archivo de entrada por evaluación. Seguir el precedente de [openbook_es.py](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/tasks/multilingual/tasks/openbook_es.py), que también usa un dataset de BSC-LT. |
| [Kirguís, PR 1070 fusionado](https://github.com/huggingface/lighteval/pull/1070#pullrequestreview-3487808436) | Incluir metadatos y documentación. Un revisor pidió considerar Inspect AI. Mantener el adaptador que ya probamos en B3. |
| [Evaluaciones suizas, PR 1243 fusionado](https://github.com/huggingface/lighteval/pull/1243/files) | Separar configuración y lógica cuando la corrección es compleja. |
| [Coreano, PR 1503 abierto](https://github.com/huggingface/lighteval/pull/1503) | La propuesta conserva un corrector propio y compara las mismas respuestas guardadas con una referencia fijada. Es evidencia de un enfoque posible y todavía está pendiente de revisión. |

## 2. Cambios propuestos

```text
src/lighteval/tasks/
├── multilingual/tasks/
│   └── ifeval_es.py              Crear · entrada y TASKS_TABLE
└── tasks/ifeval/
    ├── main.py                   Reutilizar sin editar
    ├── instructions.py           Reutilizar sin editar
    ├── instructions_registry.py  Mantener para inglés y francés
    ├── instructions_utils.py     Mantener sin editar
    ├── instructions_es.py        Crear · 25 IDs, clases y parámetros
    └── scoring_es.py             Crear · dos pasadas y adaptadores

tests/unit/tasks/test_ifeval_es.py Crear · regresión con casos fijos
README.md                          Editar · descubrimiento, instalación y ejemplo
pyproject.toml                     Editar · ijson en extended_tasks si conservamos el respaldo de B3
```

[Registry](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/tasks/registry.py#L319-L380) carga archivos `*.py` directos de `multilingual/tasks/` al activar el indicador multilingüe. Encuentra las configuraciones en `TASKS_TABLE`. Dentro de `tasks/tasks/` importa el `main.py` de cada subdirectorio. Los dos auxiliares españoles se importarían desde la entrada española y quedarían fuera del camino inglés. La entrada tampoco debe cargar modelos, descargar archivos ni importar dependencias opcionales de forma incondicional.

### Paso 1 · Definir la tarea en ifeval_es.py

Incluir el encabezado de metadatos (`name`, `dataset`, `abstract`, `languages`, `tags` y `paper`). Reutilizar `ifeval_prompt` y guardar `key` en `doc.specific` para rastrear diferencias. Copiar el texto sin traducciones ni prefijos. Esta es una propuesta de configuración, con importaciones y funciones auxiliares omitidas.

```python
ifeval_es = LightevalTaskConfig(
    name="ifeval-es",
    prompt_function=ifeval_es_prompt,
    hf_repo="BSC-LT/IFEval_es",
    hf_subset="default",
    hf_revision="9d595fc42ac6df86998633aaa79c2ab17dfb1851",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    num_fewshots=0,
    generation_size=1280,
    stop_sequence=[],
    metrics=[replace(ifeval_metrics, sample_level_fn=IFEvalESMetrics())],
    sample_fields=record_to_sample,
    solver=list(ifeval.solver),
    scorer=ifeval_es_scorer(),
    version=1,
)
TASKS_TABLE = [ifeval_es]
```

`replace` crea una copia de la métrica. Solo cambia el cálculo por respuesta. Se conservan los cuatro nombres, la categoría generativa y las funciones de agregación. El motor inglés y el francés siguen apuntando al objeto original. Eliminar los filtros de B1 y B2. Evitar importar archivos del prototipo y evitar cargar a la vez la tarea externa A del mismo nombre en el mismo registro.

### Paso 2 · Consolidar las clases en instructions_es.py

Partir de un diccionario explícito con las 25 claves que empiezan por `es:`. Estas cuatro filas clasifican las reglas por su origen y conservan las dos protecciones de B3.

| Cantidad | Destino |
|---|---|
| 11 | Clases de Lighteval sin cambios. Existencia, prohibidas, cantidad de párrafos, marcadores, destacados, secciones, título, dos respuestas, repetir consigna, sin coma y comillas. |
| 1 | `JsonFormat` hereda la lectura original y solo ante `RecursionError` usa `ijson` para validar por eventos. |
| 7 | Adaptaciones de B2. Frecuencia de palabra y de letra, idioma con semilla de B3, viñetas, respuestas restringidas, posdata y frase final. |
| 6 | Reglas de B3. Minúsculas, mayúsculas, primera palabra del párrafo indicado, total de palabras, palabras en mayúsculas y oraciones. |

```python
# Extracto del registro local de español
INSTRUCTION_DICT_ES = {
    "es:startend:quotation": common.QuotationChecker,
    "es:keywords:frequency": KeywordFrequencyChecker,
    "es:change_case:spanish_lowercase": LowercaseLettersSpanishChecker,
    "es:detectable_format:json_format": JsonFormat,
    # 21 entradas restantes
}
```

Un único `build_checker` reúne la preparación dispersa entre B2 y B3. Copiar los parámetros, validar el ID, preparar omisiones y realizar los sorteos en el orden de A, incluidos los de marcadores, destacados y secciones. Construir una instancia por aparición y modo. Dos apariciones del mismo ID pueden tener límites distintos. Un ID desconocido o una lista desalineada debe producir un error explícito.

Conservar la procedencia y los avisos del código adaptado. Enlazar la referencia fijada en los comentarios. La instalación del usuario no necesita `lm_eval`.

### Paso 3 · Puntuar en scoring_es.py

[El motor inglés](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/tasks/tasks/ifeval/main.py#L89-L136) instancia cada instrucción una vez para ambos modos. [EleutherAI](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual/utils.py#L110-L121) termina la pasada estricta completa y vuelve a construir las instrucciones en la flexible. Cambiar solo el diccionario del motor inglés perdería esta diferencia.

```python
def score_text(doc, text):
    strict = check_rules(doc, [text])
    loose = check_rules(doc, _preprocess_response(text))
    return {
        "prompt_level_strict_acc": int(all(strict)),
        "inst_level_strict_acc": strict,
        "prompt_level_loose_acc": int(all(loose)),
        "inst_level_loose_acc": loose,
    }
```

Dentro de cada llamada, `check_rules` crea el corrector de cada aparición y comprueba si alguna variante no vacía pasa. No se vuelve a sortear por variante. Usar `_preprocess_response` original y cubrir esa importación interna con pruebas. El promedio por instrucción agrupa todas las apariciones y el promedio por consigna da el mismo peso a cada fila.

Ejemplo de regresión. Aislando la frecuencia de letra de la fila 1122, con `letter="#"`, semilla de Python 0 y texto `yyyy`, el motor inglés aprueba los dos modos. A y B3 aprueban estricto y fallan flexible porque sortean otra letra. El caso ya está en [la prueba local](../tests/test_b3_compat.py#L171).

La clase `IFEvalESMetrics` pasa `model_response.final_text[0]` a `score_text`. El adaptador de Inspect AI usa `state.output.completion` y expone los dos resultados por consigna como el inglés. [La CLI de Inspect](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/main_inspect.py#L438) desactiva la carga multilingüe. Además, su cargador omite `hf_revision`. Verificar el adaptador por Python y comparar los datos que recibió. [El PR 1199](https://github.com/huggingface/lighteval/pull/1199) trata parte del problema por separado.

### Paso 4 · Dependencias y límites de equivalencia

- [pyproject.toml](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/pyproject.toml#L86-L131) incluye `pycountry` en la base. En una comprobación de lectura de las 541 filas, sus nombres para los 24 códigos de idioma coincidieron con los de `iso639-lang` en las 31 apariciones. Probar su sustitución en C2. Esta comprobación solo cubre la resolución de códigos.
- `langdetect` y `spacy` ya figuran en `extended_tasks`. Documentar los extras junto con `multilingual`. Preparar `es_core_news_sm` para palabras, palabras en mayúsculas y oraciones. Usar `xx_sent_ud_sm` para oraciones cuando el detector elige otro idioma. Cargar cada modelo una vez al necesitarlo. Un modelo ausente debe provocar un error de instalación explicativo.
- Conservar la fábrica privada de B3 con semilla 0 salvo que exista una semilla explícita. A puede variar sin semilla. Sincronizar ambas semillas al comparar las implementaciones.
- Para mantener la protección JSON de B3, declarar `ijson` en el extra opcional y cargarlo solo en caso de recursión. Comprobar que no se depende de una instalación transitiva. La alternativa por eventos valida JSON estándar y puede diferir con extensiones como `NaN`. Documentar por separado los casos en que A lanza una excepción y B3 devuelve una puntuación. La decisión de generalizar este cambio a otros idiomas quedaría para otra contribución.

## 3. Pruebas de aceptación de C2 y C3

Estos son controles futuros. La implementación nativa todavía no existe.

1. Verificar que el registro base sigue cargando y que `load_multilingual=True` descubre `ifeval-es` una vez. Confirmar que listar tareas no carga spaCy ni requiere sus modelos.
2. Probar un caso positivo y otro negativo por regla con datos pequeños, más repeticiones de IDs, respuestas vacías, variantes y campos ausentes. Comprobar que se mantiene el comportamiento de inglés y francés sobre entradas controladas.
3. Verificar `test` con las 541 filas, 834 apariciones y 25 IDs. Repetir las 5.410 comparaciones de A, B3 y la tarea nativa con las mismas respuestas y semillas. Verificar las cuatro métricas, sus promedios y el estado aleatorio posterior. Separar los casos sintéticos de robustez.
4. Probar `apply_metric` y el adaptador Python de Inspect AI con respuestas fijas. Mantener las pruebas unitarias independientes de la descarga completa y del corrector externo.
5. Ejecutar los controles del proyecto en el fork. El [README](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/README.md#L173-L193) describe `.[dev]` y `pre-commit`. El [Makefile](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/Makefile) usa Ruff en `make quality`. En el futuro entorno CPU, comprobar la selección con el siguiente comando.

```bash
lighteval tasks inspect ifeval-es --load-multilingual --num-samples 1
```

Este comando inspecciona una muestra. La prueba de puntuación requiere además una respuesta y la ejecución de la métrica. En los backends nativos como `accelerate` el indicador se llama `--load-tasks-multilingual`.

## 4. Antes de proponer el cambio

Usar la [plantilla de evaluación](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/.github/ISSUE_TEMPLATE/evaluation-task-request.md) para explicar utilidad, uso conocido, dataset, artículo y referencia. Sugerencia de título en inglés, `[EVAL] Add Spanish IFEval (BSC-LT/IFEval_es)`. Confirmar con los mantenedores la ubicación y el alcance de las protecciones específicas de B3. Ninguna publicación forma parte de C1.
