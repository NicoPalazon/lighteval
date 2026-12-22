"""Probe English, French and Spanish IFEval on controlled inputs without model inference."""

import asyncio
import random
from unittest.mock import patch

import langdetect
import torch
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState
from langdetect.lang_detect_exception import ErrorCode
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.multilingual.tasks.french import ifeval_fr_task
from lighteval.tasks.multilingual.tasks.ifeval_es import ifeval_es
from lighteval.tasks.tasks.ifeval.main import ifeval

TASKS = (ifeval, ifeval_fr_task, ifeval_es)
LANGUAGE = "language:response_language"
JSON = "detectable_format:json_format"
INTRO = 'Introducción\n{"a":1}'


def row_for(task, rule, params):
    prefix = "es:" if task is ifeval_es else ""
    return {
        "key": 1,
        "prompt": "Test",
        "instruction_id_list": [prefix + rule],
        "kwargs": [params],
    }


def score(task, rule, params, text):
    random.seed(0)
    doc = task.prompt_function(row_for(task, rule, params))
    (result,) = apply_metric([ModelResponse(text=[text])], [doc], task.metrics)
    return tuple(
        bool(result[f"prompt_level_{mode}_acc"]) for mode in ("strict", "loose")
    )


def compare(rule, params, text, expected):
    actual = []
    for task in TASKS:
        try:
            actual.append(score(task, rule, params, text))
        except (ValueError, RecursionError, langdetect.LangDetectException) as exc:
            actual.append(type(exc).__name__)
    assert actual == expected, (rule, actual, expected)
    print(rule, actual)


async def check_inspect():
    assert ifeval_fr_task.sample_fields is None
    for task in (ifeval, ifeval_es):
        sample = task.sample_fields(row_for(task, JSON, {}))
        state = TaskState(
            model=ModelName("mockllm/model"),
            sample_id=1,
            epoch=1,
            input=sample.input,
            metadata=sample.metadata,
            messages=[],
            output=ModelOutput.from_content("mockllm/model", INTRO),
        )
        result = await task.scorer(state, Target(""))
        assert result.value == {
            "prompt_level_strict_acc": 0,
            "prompt_level_loose_acc": 1,
        }
        print(task.name, "Inspect", result.value)


def main():
    if torch.version.cuda is not None or not __debug__:
        raise RuntimeError("Run with CPU-only PyTorch and assertions enabled")
    assert ifeval.metrics[0] is ifeval_fr_task.metrics[0]
    yes, no = (True, True), (False, False)
    langdetect.DetectorFactory.seed = 0
    compare(JSON, {}, INTRO, [(False, True)] * 3)
    compare(JSON, {}, "[" * 2000 + "0" + "]" * 2000, ["RecursionError"] * 3)
    compare(
        "detectable_format:number_bullet_lists",
        {"num_bullets": 2},
        "- sol\n- luna",
        [yes, yes, no],
    )
    compare("detectable_format:constrained_response", {}, "Sí.", [no, no, yes])
    compare(
        "keywords:frequency",
        {"keyword": "sol", "frequency": 2, "relation": "less than"},
        "sol sol",
        [no, no, yes],
    )
    compare(LANGUAGE, {"language": "es"}, "12345", [yes] * 3)
    compare(LANGUAGE, {}, "12345", [yes, yes, "ValueError"])
    for seed, expected in ((0, yes), (1, no)):
        langdetect.DetectorFactory.seed = seed
        compare(LANGUAGE, {"language": "es"}, "la plaza", [expected] * 3)
    error = langdetect.LangDetectException(
        ErrorCode.FileLoadError, "simulated profile failure"
    )
    with patch.object(langdetect, "detect", side_effect=error):
        compare(LANGUAGE, {"language": "es"}, "Hola", [yes, yes, "LangDetectException"])
    asyncio.run(check_inspect())


if __name__ == "__main__":
    main()
