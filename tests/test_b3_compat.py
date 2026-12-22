"""Contrato del IFEval original de Lighteval y su vía Inspect AI, con texto fijo."""

import asyncio
import os
import random
from pathlib import Path

import pytest
import torch
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState
from langdetect import DetectorFactory
from lighteval.main_inspect import get_inspect_ai_task
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry
from lighteval.tasks.tasks.ifeval import main as native

import ifeval_es_b1 as b1

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def task():
    assert torch.version.cuda is None
    if os.environ.get("IFEVAL_ES_NATIVE") == "1":
        registry = Registry(tasks="ifeval-es", load_multilingual=True)
        return registry.load_tasks()["ifeval-es|0"]
    registry = Registry(
        tasks="ifeval-es-b3", custom_tasks=str(ROOT / "ifeval_es_b3.py")
    )
    return registry.load_tasks()["ifeval-es-b3|0"]


def test_ocho_variantes():
    text = "*Intro*\n  **Sol**  \n*Fin*"
    assert native._preprocess_response(text) == [
        text,
        "Intro\n  Sol  \nFin",
        "**Sol**  \n*Fin*",
        "*Intro*\n  **Sol**",
        "**Sol**",
        "Sol  \nFin",
        "Intro\n  Sol",
        "Sol",
    ]
    assert native._preprocess_response("Sol") == ["Sol", "Sol", "", "", "", "", "", ""]


def test_entrada_y_agregacion(task):
    assert task.metrics[0].category == native.ifeval_metrics.category
    assert task.metrics[0].metric_name == native.submetric_names
    assert task.metrics[0].higher_is_better == native.ifeval_metrics.higher_is_better
    assert task.aggregation() == native.ifeval_metrics.corpus_level_fn
    doc = task.formatter(
        {
            "key": 1,
            "prompt": "Prueba",
            "instruction_id_list": [
                "es:detectable_format:title",
                "es:startend:quotation",
            ],
            "kwargs": [{}, {}],
        }
    )
    single = task.formatter(
        {
            "key": 2,
            "prompt": "Prueba",
            "instruction_id_list": ["es:punctuation:no_comma"],
            "kwargs": [{}],
        }
    )
    # Solo cuenta el primer texto final. En flexible cada regla usa su propia variante.
    responses = [
        ModelResponse(
            text=["ignorado"], text_post_processed=['<<Viaje>>\n"Hola"', '"otra"']
        ),
        ModelResponse(text=["Hola", "Hola, mundo"]),
    ]
    scores = apply_metric(responses, [doc, single], task.metrics)
    assert scores[0]["inst_level_strict_acc"] == [True, False]
    assert scores[0]["inst_level_loose_acc"] == [True, True]
    assert {
        k: fn([s[k] for s in scores]) for k, fn in task.aggregation().items()
    } == pytest.approx(
        {
            "prompt_level_strict_acc": 1 / 2,
            "inst_level_strict_acc": 2 / 3,
            "prompt_level_loose_acc": 1,
            "inst_level_loose_acc": 1,
        }
    )
    for text in ("", "  ", "\n\n"):
        (result,) = apply_metric([ModelResponse(text=[text])], [single], task.metrics)
        assert (
            result["inst_level_strict_acc"] == result["inst_level_loose_acc"] == [False]
        )


def test_motor_original_con_reglas_compartidas(task):
    count = 0
    texts = ['<<Viaje>>\n"Hola"', "Introducción\n" + '{"dato": 1}', "   "]
    responses = [ModelResponse(text=[t]) for t in texts]
    for doc in task.get_docs():
        ids = doc.specific["instructions_id_list"]
        if not set(ids) <= b1.INSTRUCTION_DICT_ES.keys():
            continue
        # Solo IDs con la misma semántica en ambos idiomas.
        original = native.ifeval_prompt(
            {
                "prompt": doc.query,
                "instruction_id_list": [r.removeprefix("es:") for r in ids],
                "kwargs": doc.specific["kwargs"],
            }
        )
        expected = apply_metric(
            responses, [original] * len(texts), [native.ifeval_metrics]
        )
        actual = apply_metric(responses, [doc] * len(texts), task.metrics)
        assert actual == expected, doc.specific
        count += 1
    assert count == 213


def test_inspect_ai_en_todas_las_filas(task, monkeypatch):
    monkeypatch.setattr(DetectorFactory, "seed", 0)
    monkeypatch.setenv("XDG_CACHE_HOME", str(ROOT / ".cache"))
    task.get_docs()
    rows = task.dataset["test"]
    inspect_task = get_inspect_ai_task(task.config)
    assert len(inspect_task.dataset) == len(rows) == 541
    (score,) = inspect_task.scorer
    text = 'Presentación\n"Samuel Gil. Experiencia en VENTAS."'
    response = ModelResponse(text=[text])

    async def check():
        for row, sample in zip(rows, inspect_task.dataset, strict=True):
            # El cargador de Inspect no pasa hf_revision. Verificar cada registro.
            assert sample.input == row["prompt"]
            assert sample.metadata == {
                k: row[k] for k in ("instruction_id_list", "kwargs")
            }
            state = TaskState(
                model=ModelName("mockllm/model"),
                sample_id=row["key"],
                epoch=1,
                input=sample.input,
                metadata=sample.metadata,
                messages=[],
                output=ModelOutput.from_content("mockllm/model", text),
            )
            random.seed(row["key"])
            (expected,) = apply_metric([response], [task.formatter(row)], task.metrics)
            random.seed(row["key"])
            actual = await score(state, Target(""))
            assert actual.value == {
                k: int(expected[k])
                for k in ("prompt_level_strict_acc", "prompt_level_loose_acc")
            }, row["key"]

    state = random.getstate()
    try:
        asyncio.run(check())
    finally:
        random.setstate(state)


def test_diferencia_intencional_en_letras_aleatorias(task):
    # El motor inglés crea una instancia para los dos modos. A y B3 crean dos.
    row = {
        "key": 1122,
        "prompt": "Prueba de la regla aislada",
        "instruction_id_list": ["keywords:letter_frequency"],
        "kwargs": [{"letter": "#", "let_frequency": 4, "let_relation": "at least"}],
    }
    response = ModelResponse(text=["yyyy"])
    state = random.getstate()
    try:
        random.seed(0)
        (english,) = apply_metric(
            [response], [native.ifeval_prompt(row)], [native.ifeval_metrics]
        )
        row["instruction_id_list"] = ["es:keywords:letter_frequency"]
        random.seed(0)
        (spanish,) = apply_metric([response], [task.formatter(row)], task.metrics)
        assert (
            english["inst_level_strict_acc"]
            == spanish["inst_level_strict_acc"]
            == [True]
        )
        assert english["inst_level_loose_acc"] == [True]
        assert spanish["inst_level_loose_acc"] == [False]
    finally:
        random.setstate(state)


def test_inspect_ai_con_respuesta_fija(task, monkeypatch, tmp_path):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    monkeypatch.setenv("XDG_CACHE_HOME", str(ROOT / ".cache"))
    task.get_docs()
    index = next(i for i, row in enumerate(task.dataset["test"]) if row["key"] == 1040)
    inspect_task = get_inspect_ai_task(task.config)
    text = 'Presentación\n"Samuel Gil. Experiencia en VENTAS."'
    model = get_model(
        "mockllm/model",
        custom_outputs=[ModelOutput.from_content("mockllm/model", text)],
    )
    (log,) = inspect_eval(
        inspect_task,
        model=model,
        limit=(index, index + 1),
        log_dir=str(tmp_path),
        display="none",
    )
    assert log.status == "success", log.error
    (sample,) = log.samples
    assert sample.output.completion == text
    (result,) = sample.scores.values()
    assert result.value == {"prompt_level_strict_acc": 0, "prompt_level_loose_acc": 1}
