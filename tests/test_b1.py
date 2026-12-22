"""Pruebas de B1 sin invocar el corrector de EleutherAI."""

import json
from pathlib import Path

import pytest
import torch
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry
from lighteval.tasks.tasks.ifeval.instructions_registry import INSTRUCTION_DICT

import ifeval_es_b1 as b1

ROOT = Path(__file__).resolve().parents[1]
REF = json.loads((ROOT / "tests/referencia.json").read_text(encoding="utf-8"))

# Cada ejemplo fija el resultado esperado sin depender del corrector externo.
CASES = {
    "keywords:existence": ({"keywords": ["río", "luna"]}, "RÍO de luna", "Río de sol"),
    "keywords:forbidden_words": ({"forbidden_words": ["mar"]}, "Martes", "El MAR"),
    "length_constraints:number_paragraphs": ({"num_paragraphs": 2}, "A***B", "A\n\nB"),
    "detectable_content:number_placeholders": (
        {"num_placeholders": 2},
        "[a] [b]",
        "[a]",
    ),
    "detectable_format:number_highlighted_sections": (
        {"num_highlights": 2},
        "*a* y *b*",
        "*a*",
    ),
    "detectable_format:multiple_sections": (
        {"section_spliter": "Día", "num_sections": 2},
        "Día 1\nDía 2",
        "Día 1",
    ),
    "detectable_format:json_format": ({}, '{"edad":7}', '{"edad":}'),
    "detectable_format:title": ({}, "<<El viaje>>", "<<  >>"),
    "combination:two_responses": ({}, "Uno******Dos", "Uno******Uno"),
    "combination:repeat_prompt": (
        {"prompt_to_repeat": "El río"},
        "EL RÍO crece",
        "Hoy el río",
    ),
    "punctuation:no_comma": ({}, "Hola mundo", "Hola, mundo"),
    "startend:quotation": ({}, '"Hola"', "«Hola»"),
}


@pytest.mark.parametrize("rule", CASES)
def test_regla_reutilizada(rule):
    full_id = f"es:{rule}"
    assert b1.INSTRUCTION_DICT_ES[full_id] is INSTRUCTION_DICT[rule]
    params, good, bad = CASES[rule]
    doc = b1.b1_prompt(
        {
            "key": 0,
            "prompt": "Prueba",
            "instruction_id_list": [full_id],
            "kwargs": [params],
        }
    )
    texts = [good, bad, "   "]
    scores = apply_metric(
        [ModelResponse(text=[t]) for t in texts], [doc] * 3, b1.ifeval_es_b1.metrics
    )
    for score, expected in zip(scores, [True, False, False], strict=True):
        for mode in ("strict", "loose"):
            assert score[f"inst_level_{mode}_acc"] == [expected]
            assert score[f"prompt_level_{mode}_acc"] is expected


def test_subconjunto_y_referencia():
    assert torch.version.cuda is None
    assert set(b1.INSTRUCTION_DICT_ES) == {f"es:{rule}" for rule in CASES}
    registry = Registry(
        tasks="ifeval-es-b1", custom_tasks=str(ROOT / "ifeval_es_b1.py")
    )
    task = registry.load_tasks()["ifeval-es-b1|0"]
    docs = task.get_docs()
    assert len(docs) == 213
    assert all(d.task_name == "ifeval-es-b1|0" and not d.fewshot_samples for d in docs)
    assert sum(len(d.specific["instructions_id_list"]) for d in docs) == 283
    (doc,) = [d for d in docs if d.specific["key"] == REF["doc"]["key"]]
    cases = REF["cases"]
    responses = [
        ModelResponse(text=["original"], text_post_processed=[c["response"]])
        for c in cases
    ]
    scores = apply_metric(responses, [doc] * len(cases), task.metrics)
    assert scores == [c["expected"] for c in cases]
    assert {
        k: fn([s[k] for s in scores]) for k, fn in task.aggregation().items()
    } == pytest.approx(
        {
            "prompt_level_strict_acc": 1 / 3,
            "inst_level_strict_acc": 4 / 6,
            "prompt_level_loose_acc": 2 / 3,
            "inst_level_loose_acc": 5 / 6,
        }
    )


def test_rechaza_reglas_pendientes():
    row = {
        **REF["doc"],
        "instruction_id_list": ["es:startend:quotation", "es:keywords:frequency"],
    }
    assert not b1.supports_row(row)
    with pytest.raises(ValueError, match="es:keywords:frequency"):
        b1.check_rules(b1.b1_prompt(row), ['"Hola"'])


def test_variantes_flexibles_por_regla():
    # El título está solo en la primera línea. Para las comillas hay que quitar esa línea.
    row = {
        **REF["doc"],
        "instruction_id_list": ["es:detectable_format:title", "es:startend:quotation"],
        "kwargs": [{}, {}],
    }
    response = ModelResponse(text=['<<Viaje>>\n"Vuelvo mañana"'])
    (score,) = apply_metric([response], [b1.b1_prompt(row)], b1.ifeval_es_b1.metrics)
    assert score["inst_level_strict_acc"] == [True, False]
    assert score["inst_level_loose_acc"] == [True, True]
