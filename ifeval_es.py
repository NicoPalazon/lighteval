"""
name:
IFEval en español (prototipo A)

dataset:
BSC-LT/IFEval_es

abstract:
Lighteval administra las consignas y agrega las métricas. EleutherAI corrige cada respuesta.

languages:
spanish

tags:
instruction-following
"""

from dataclasses import replace
from functools import lru_cache

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks.ifeval.main import ifeval_metrics, ifeval_prompt


DATASET_REVISION = "9d595fc42ac6df86998633aaa79c2ab17dfb1851"


def ifeval_es_prompt(line: dict, task_name: str = "") -> Doc:
    """Reutiliza el formato de IFEval y preserva la clave original que pide EleutherAI."""
    doc = ifeval_prompt(line, task_name)
    doc.specific["key"] = line["key"]
    return doc


@lru_cache(maxsize=1)
def load_reference_scorer():
    """El registro y la inspección no necesitan cargar los modelos de spaCy."""
    try:
        from lm_eval.tasks.ifeval.multilingual.utils import process_results
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "No se pudo cargar el corrector de IFEval-es. Revisá lm-eval[ifeval], "
            "iso639-lang y los modelos de spaCy es_core_news_sm, ca_core_news_sm "
            "y xx_sent_ud_sm. Consultá README.md."
        ) from exc
    return process_results


class IFEvalESMetrics(SampleLevelComputation):
    """Adapta una respuesta de Lighteval al corrector multilingüe original."""

    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs) -> dict:
        original = {
            "key": doc.specific["key"],
            "prompt": doc.query,
            "instruction_id_list": doc.specific["instructions_id_list"],
            "kwargs": doc.specific["kwargs"],
        }
        process_results = load_reference_scorer()
        return process_results(original, [model_response.final_text[0]])


# Conservamos las cuatro métricas y sus agregaciones sin modificar IFEval en inglés.
ifeval_es_metrics = replace(ifeval_metrics, sample_level_fn=IFEvalESMetrics())

ifeval_es = LightevalTaskConfig(
    name="ifeval-es",
    prompt_function=ifeval_es_prompt,
    hf_repo="BSC-LT/IFEval_es",
    hf_subset="default",
    hf_revision=DATASET_REVISION,
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    num_fewshots=0,
    metrics=[ifeval_es_metrics],
    generation_size=1280,
    stop_sequence=[],
    version=1,
)

TASKS_TABLE = [ifeval_es]
