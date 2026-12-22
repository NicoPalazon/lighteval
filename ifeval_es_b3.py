"""IFEval en español B3. Tarea completa con corrección local."""

from dataclasses import replace

from inspect_ai.scorer import Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState
from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks.ifeval.main import (
    _preprocess_response,
    ifeval,
    ifeval_metrics,
    ifeval_prompt,
    record_to_sample,
)

import ifeval_es_b2 as b2
import instructions_es_b3 as es

NEW_RULES = {
    "es:length_constraints:number_words": es.NumberOfWords,
    "es:change_case:capital_word_frequency": es.CapitalWordFrequencyChecker,
    "es:length_constraints:number_sentences": es.NumberOfSentences,
    "es:change_case:spanish_lowercase": es.LowercaseLettersSpanishChecker,
    "es:change_case:spanish_capital": es.CapitalLettersSpanishChecker,
    "es:length_constraints:nth_paragraph_first_word": es.ParagraphFirstWordCheck,
}
# Las dos subclases preservan la preparación original y solo cambian la comprobación.
B3_OVERRIDES = {
    "es:language:response_language": es.ResponseLanguageChecker,
    "es:detectable_format:json_format": es.JsonFormat,
}
INSTRUCTION_DICT_ES = {**b2.INSTRUCTION_DICT_ES, **NEW_RULES, **B3_OVERRIDES}


def build_checker(rule: str, params: dict):
    if rule not in INSTRUCTION_DICT_ES:
        raise ValueError(f"Regla fuera de B3: {rule}")
    kwargs = es.prepare_params(rule, params)
    if rule in b2.INSTRUCTION_DICT_ES and rule not in B3_OVERRIDES:
        return b2.build_checker(rule, kwargs)
    checker = INSTRUCTION_DICT_ES[rule](rule)
    checker.build_description(**kwargs)
    return checker


def check_rules(doc: Doc, candidates: list[str]) -> list[bool]:
    ids = doc.specific["instructions_id_list"]
    if not ids:
        raise ValueError("B3 requiere al menos una regla")
    results = []
    for rule, params in zip(ids, doc.specific["kwargs"], strict=True):
        checker = build_checker(rule, params)
        results.append(
            any(t.strip() and checker.check_following(t) for t in candidates)
        )
    return results


def score_text(doc: Doc, text: str) -> dict:
    strict = check_rules(doc, [text])
    loose = check_rules(doc, _preprocess_response(text))
    return {
        "prompt_level_strict_acc": all(strict),
        "inst_level_strict_acc": strict,
        "prompt_level_loose_acc": all(loose),
        "inst_level_loose_acc": loose,
    }


class IFEvalB3Metrics(SampleLevelComputation):
    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs) -> dict:
        return score_text(doc, model_response.final_text[0])


@scorer(
    metrics={
        "prompt_level_strict_acc": [accuracy(), stderr()],
        "prompt_level_loose_acc": [accuracy(), stderr()],
    }
)
def ifeval_es_scorer():
    """Inspect AI expone solo las dos métricas de consigna del IFEval original."""

    async def score(state: TaskState, target: Target) -> Score:
        doc = ifeval_prompt({"prompt": state.input, **state.metadata})
        results = score_text(doc, state.output.completion)
        return Score(
            value={
                name: int(results[name])
                for name in ("prompt_level_strict_acc", "prompt_level_loose_acc")
            },
            explanation=str(state.metadata["instruction_id_list"]),
        )

    return score


# Se evalúa todo el split. Si aparece un ID inesperado, se informa el error.
ifeval_es_b3 = replace(
    b2.ifeval_es_b2,
    name="ifeval-es-b3",
    hf_filter=None,
    sample_fields=record_to_sample,
    solver=list(ifeval.solver),
    scorer=ifeval_es_scorer(),
    metrics=[replace(ifeval_metrics, sample_level_fn=IFEvalB3Metrics())],
)

TASKS_TABLE = [ifeval_es_b3]
