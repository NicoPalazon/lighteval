"""Comparación de B3 con A sobre respuestas fijas, sin generación."""

import random
from pathlib import Path

import pytest
import spacy
import torch
from langdetect import DetectorFactory
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry

import ifeval_es_b3 as b3
from ifeval_es import load_reference_scorer

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {
    "es:length_constraints:number_words": 52,
    "es:change_case:capital_word_frequency": 25,
    "es:length_constraints:number_sentences": 52,
    "es:change_case:spanish_lowercase": 39,
    "es:change_case:spanish_capital": 25,
    "es:length_constraints:nth_paragraph_first_word": 12,
}
SPANISH = "mañana iremos a la plaza con los niños para ver cómo vuelan los pájaros."
ENGLISH = "the children are playing in the garden with their friends this afternoon."


@pytest.fixture(scope="module")
def tasks():
    assert torch.version.cuda is None
    spacy.require_cpu()
    load_reference_scorer()

    def load(name, filename):
        return Registry(tasks=name, custom_tasks=str(ROOT / filename)).load_tasks()[
            name + "|0"
        ]

    a = load("ifeval-es", "ifeval_es.py")
    b = load("ifeval-es-b3", "ifeval_es_b3.py")
    assert a.dataset_revision == b.dataset_revision
    return a, b


@pytest.fixture(autouse=True)
def seeded(monkeypatch):
    state = random.getstate()
    monkeypatch.setattr(DetectorFactory, "seed", 0)
    random.seed(0)
    yield
    random.setstate(state)


def examples(rule, params):
    match rule:
        case "es:change_case:spanish_lowercase" | "es:change_case:spanish_capital":
            transform = str.lower if rule.endswith("lowercase") else str.upper
            good = transform(SPANISH)
            return [
                good,
                SPANISH.capitalize(),
                transform(ENGLISH),
                "12345",
                "Intro\n" + good,
                "  ",
            ]
        case "es:length_constraints:nth_paragraph_first_word":
            blocks = ["Otro párrafo."] * params["num_paragraphs"]
            index = params["nth_paragraph"] - 1
            prefix = params["first_word"].upper()
            blocks[index] = f'"{prefix}," y el resto.'
            good = "\n\n".join(blocks)
            return [
                good,
                good.replace(prefix, "Otra cosa"),
                good + "\n\nMás.",
                "Inicio\n" + good,
                good.replace(prefix, "¿" + prefix),
                "  ",
            ]
        case "es:length_constraints:number_words":
            n = params["num_words"]
            boundary = " ".join(["niño"] * n)
            return [
                boundary,
                boundary + " sol",
                " ".join(["niño"] * (n - 1)),
                "1. " + boundary,
                "¡Hola,   mundo! 2026",
                "   ",
            ]
        case "es:change_case:capital_word_frequency":
            n = params["capital_frequency"]
            boundary = "ÁRBOL " * n
            return [
                boundary,
                boundary + "ÑANDÚ",
                "ÁRBOL " * (n - 1) + "uno",
                "¡ONU! ¿DNI? 123",
                "Intro\n" + boundary,
                "   ",
            ]
        case "es:length_constraints:number_sentences":
            n = params["num_sentences"]
            sentence = "Hoy sale el sol. "
            boundary = sentence * n
            return [
                boundary,
                boundary + sentence,
                sentence * (n - 1) or "123",
                "1. El Sr. Gómez llegó.\n* ¿Lo viste?",
                ENGLISH + " It is raining.",
                "   ",
            ]
        case _:
            raise AssertionError(rule)


def compare(tasks, original, local, texts):
    a, b = tasks
    responses = [ModelResponse(text=[t]) for t in texts]
    state = random.getstate()
    expected = apply_metric(responses, [original] * len(texts), a.metrics)
    after = random.getstate()
    random.setstate(state)
    actual = apply_metric(responses, [local] * len(texts), b.metrics)
    assert random.getstate() == after, original.specific
    for text, ref, score in zip(texts, expected, actual, strict=True):
        assert score == ref, (original.specific, text[:100], ref, score)
    return expected, actual


@pytest.mark.parametrize("rule", COUNTS)
def test_regla_aislada(tasks, rule):
    a, b = tasks
    comparisons = 0
    outcomes = set()
    for doc in a.eval_docs():
        for kind, params in zip(
            doc.specific["instructions_id_list"], doc.specific["kwargs"], strict=True
        ):
            if kind != rule:
                continue
            row = {
                "key": doc.specific["key"],
                "prompt": doc.query,
                "instruction_id_list": [kind],
                "kwargs": [params],
            }
            _, scores = compare(
                tasks, a.formatter(row), b.formatter(row), examples(rule, params)
            )
            comparisons += len(scores)
            outcomes.update(s["prompt_level_strict_acc"] for s in scores)
    assert outcomes == {True, False}
    assert comparisons == 6 * COUNTS[rule]
    print(f"{rule} · {comparisons} comparaciones")


def test_conjunto_completo(tasks):
    a, b = tasks
    docs = {d.specific["key"]: d for d in a.get_docs()}
    local = {d.specific["key"]: d for d in b.get_docs()}
    assert len(docs) == len(local) == 541
    assert docs.keys() == local.keys()
    assert b.config.hf_filter is None
    ids = [r for d in local.values() for r in d.specific["instructions_id_list"]]
    assert len(ids) == 834 and len(set(ids)) == 25
    assert set(ids) == set(b3.INSTRUCTION_DICT_ES)
    assert set(COUNTS) == set(b3.NEW_RULES)
    refs, results = [], []
    for key, original in docs.items():
        doc = local[key]
        assert original.specific == doc.specific and original.query == doc.query
        assert doc.task_name == "ifeval-es-b3|0" and not doc.fewshot_samples
        # Tres controles para todas las filas, incluso si hay varias reglas o IDs repetidos.
        texts = [
            SPANISH,
            'Introducción\n"' + SPANISH.upper() + '"',
            "1. Ayer llovió.\n* Hoy sale el sol.\nFin",
        ]
        expected, actual = compare(tasks, original, doc, texts)
        refs.extend(expected)
        results.extend(actual)
    assert len(results) == 1623
    for name, aggregate in a.aggregation().items():
        expected = aggregate([r[name] for r in refs])
        observed = b.aggregation()[name]([r[name] for r in results])
        assert observed == pytest.approx(expected)
    print(
        f"{len(docs)} consignas · {len(ids)} instrucciones · {len(results)} comparaciones"
    )


def test_dos_limites_y_comillas_1040(tasks):
    a, b = tasks
    original = next(d for d in a.get_docs() if d.specific["key"] == 1040)
    local = next(d for d in b.get_docs() if d.specific["key"] == 1040)
    assert original.specific["instructions_id_list"] == [
        "es:change_case:capital_word_frequency",
        "es:change_case:capital_word_frequency",
        "es:startend:quotation",
    ]
    good = '"Samuel Gil. Experiencia en VENTAS."'
    texts = [
        good,
        good.lower(),
        "Presentación\n" + good,
        '"' + " ".join(["VENTAS"] * 10) + '"',
        '"' + " ".join(["VENTAS"] * 11) + '"',
    ]
    _, scores = compare(tasks, original, local, texts)
    assert [s["inst_level_strict_acc"] for s in scores] == [
        [True, True, True],
        [True, False, True],
        [True, True, False],
        [True, True, True],
        [False, True, True],
    ]
    assert [s["prompt_level_loose_acc"] for s in scores] == [
        True,
        False,
        True,
        True,
        False,
    ]
