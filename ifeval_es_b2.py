"""IFEval en español B2. Doce reglas de B1 y siete adaptaciones locales."""

import random
from dataclasses import replace

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks.ifeval.main import _preprocess_response, ifeval_metrics

import ifeval_es_b1 as b1
import instructions_es as es

ADAPTED_RULES = {
    "es:keywords:frequency": es.KeywordFrequencyChecker,
    "es:keywords:letter_frequency": es.LetterFrequencyChecker,
    "es:language:response_language": es.ResponseLanguageChecker,
    "es:detectable_format:number_bullet_lists": es.BulletListChecker,
    "es:detectable_format:constrained_response": es.ConstrainedResponseChecker,
    "es:detectable_content:postscript": es.PostscriptChecker,
    "es:startend:end_checker": es.EndChecker,
}
INSTRUCTION_DICT_ES = {**b1.INSTRUCTION_DICT_ES, **ADAPTED_RULES}

# Estas clases de Lighteval usan directamente >=. A además sortea una relación
# al construir la descripción, aunque después la ignora al puntuar.
_IMPLICIT_RELATION = {
    "es:detectable_content:number_placeholders",
    "es:detectable_format:number_highlighted_sections",
    "es:detectable_format:multiple_sections",
}


def supports_row(row: dict) -> bool:
    ids = row["instruction_id_list"]
    return bool(ids) and all(rule in INSTRUCTION_DICT_ES for rule in ids)


def build_checker(rule: str, params: dict):
    if rule not in INSTRUCTION_DICT_ES:
        raise ValueError(f"Regla fuera de B2: {rule}")
    checker = INSTRUCTION_DICT_ES[rule](rule)
    kwargs = {k: v for k, v in params.items() if v}
    if rule in _IMPLICIT_RELATION:
        relation = kwargs.pop("relation", None)
        checker.build_description(**kwargs)
        if relation is None:
            # Mantener el orden de los sorteos de A para las letras # y !.
            random.choice(("at least", "less than"))
    else:
        checker.build_description(**kwargs)
    return checker


def check_rules(doc: Doc, candidates: list[str]) -> list[bool]:
    ids = doc.specific["instructions_id_list"]
    if not ids:
        raise ValueError("B2 requiere al menos una regla")
    results = []
    for rule, params in zip(ids, doc.specific["kwargs"], strict=True):
        checker = build_checker(rule, params)
        results.append(
            any(t.strip() and checker.check_following(t) for t in candidates)
        )
    return results


class IFEvalB2Metrics(SampleLevelComputation):
    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs) -> dict:
        text = model_response.final_text[0]
        results = {}
        for mode, candidates in (
            ("strict", [text]),
            ("loose", _preprocess_response(text)),
        ):
            # A vuelve a construir los correctores en la segunda pasada.
            passed = check_rules(doc, candidates)
            results[f"inst_level_{mode}_acc"] = passed
            results[f"prompt_level_{mode}_acc"] = all(passed)
        return results


# Conservar el formateador, la revisión del dataset y las agregaciones de B1.
ifeval_es_b2 = replace(
    b1.ifeval_es_b1,
    name="ifeval-es-b2",
    hf_filter=supports_row,
    metrics=[replace(ifeval_metrics, sample_level_fn=IFEvalB2Metrics())],
)

TASKS_TABLE = [ifeval_es_b2]
