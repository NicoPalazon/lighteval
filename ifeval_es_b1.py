"""
name:
IFEval en español B1 (subconjunto de 12 reglas)

dataset:
BSC-LT/IFEval_es

abstract:
Solo incluye consignas cuyas reglas ya tienen un corrector equivalente en Lighteval.

languages:
spanish

tags:
instruction-following
"""

from dataclasses import replace

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks.ifeval import instructions as common
from lighteval.tasks.tasks.ifeval.main import (
    _preprocess_response,
    ifeval_metrics,
    ifeval_prompt,
)

# Lista explícita: quitar "es:" a cualquier ID aceptaría reglas con otra semántica.
INSTRUCTION_DICT_ES = {
    "es:keywords:existence": common.KeywordChecker,
    "es:keywords:forbidden_words": common.ForbiddenWords,
    "es:length_constraints:number_paragraphs": common.ParagraphChecker,
    "es:detectable_content:number_placeholders": common.PlaceholderChecker,
    "es:detectable_format:number_highlighted_sections": common.HighlightSectionChecker,
    "es:detectable_format:multiple_sections": common.SectionChecker,
    "es:detectable_format:json_format": common.JsonFormat,
    "es:detectable_format:title": common.TitleChecker,
    "es:combination:two_responses": common.TwoResponsesChecker,
    "es:combination:repeat_prompt": common.RepeatPromptThenAnswer,
    "es:punctuation:no_comma": common.CommaChecker,
    "es:startend:quotation": common.QuotationChecker,
}


def supports_row(row: dict) -> bool:
    """El subconjunto B1 solo admite filas completas."""
    ids = row["instruction_id_list"]
    return bool(ids) and all(rule in INSTRUCTION_DICT_ES for rule in ids)


def b1_prompt(line: dict, task_name: str = "") -> Doc:
    doc = ifeval_prompt(line, task_name)
    doc.specific["key"] = line["key"]
    return doc


def check_rules(doc: Doc, candidates: list[str]) -> list[bool]:
    """Cada regla puede aprobar con una variante distinta de la respuesta."""
    ids = doc.specific["instructions_id_list"]
    if not ids:
        raise ValueError("B1 requiere al menos una regla")
    results = []
    for rule, params in zip(ids, doc.specific["kwargs"], strict=True):
        if rule not in INSTRUCTION_DICT_ES:
            raise ValueError(f"Regla fuera de B1: {rule}")
        checker = INSTRUCTION_DICT_ES[rule](rule)
        # El corrector de referencia descarta los parámetros con valores falsos.
        checker.build_description(**{k: v for k, v in params.items() if v})
        results.append(
            any(text.strip() and checker.check_following(text) for text in candidates)
        )
    return results


class IFEvalB1Metrics(SampleLevelComputation):
    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs) -> dict:
        text = model_response.final_text[0]
        # Como en EleutherAI, cada pasada crea sus propias instancias.
        strict = check_rules(doc, [text])
        loose = check_rules(doc, _preprocess_response(text))
        return {
            "prompt_level_strict_acc": all(strict),
            "inst_level_strict_acc": strict,
            "prompt_level_loose_acc": all(loose),
            "inst_level_loose_acc": loose,
        }


ifeval_es_b1 = LightevalTaskConfig(
    name="ifeval-es-b1",
    prompt_function=b1_prompt,
    hf_repo="BSC-LT/IFEval_es",
    hf_subset="default",
    hf_revision="9d595fc42ac6df86998633aaa79c2ab17dfb1851",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    hf_filter=supports_row,
    num_fewshots=0,
    metrics=[replace(ifeval_metrics, sample_level_fn=IFEvalB1Metrics())],
    generation_size=1280,
    stop_sequence=[],
    version=1,
)

TASKS_TABLE = [ifeval_es_b1]
