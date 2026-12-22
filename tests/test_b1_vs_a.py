"""Compara dos implementaciones independientes de la corrección, con texto fijo."""

from collections import Counter
from pathlib import Path

import pytest
import torch
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry

import ifeval_es_b1 as b1

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tasks():
    assert torch.version.cuda is None
    import spacy

    spacy.require_cpu()
    reference = Registry(tasks="ifeval-es", custom_tasks=str(ROOT / "ifeval_es.py"))
    local = Registry(tasks="ifeval-es-b1", custom_tasks=str(ROOT / "ifeval_es_b1.py"))
    a = reference.load_tasks()["ifeval-es|0"]
    b = local.load_tasks()["ifeval-es-b1|0"]
    assert a.dataset_revision == b.dataset_revision
    return a, b


def examples(rule, params):
    """Construye un acierto y un fallo estrictos a partir de los parámetros reales."""
    match rule:
        case "es:keywords:existence":
            return " ".join(params["keywords"]).upper(), "..."
        case "es:keywords:forbidden_words":
            return "Hoy brilla el sol.", " ".join(params["forbidden_words"]).upper()
        case "es:length_constraints:number_paragraphs":
            return "***".join(["Sol"] * params["num_paragraphs"]), "Sol"
        case "es:detectable_content:number_placeholders":
            return "[fecha] " * params["num_placeholders"], "Fecha"
        case "es:detectable_format:number_highlighted_sections":
            return "*luz* " * params["num_highlights"], "luz"
        case "es:detectable_format:multiple_sections":
            label = params["section_spliter"]
            return "\n".join(
                f"{label} {i + 1}" for i in range(params["num_sections"])
            ), label
        case "es:detectable_format:json_format":
            return '{"texto":"Café"}', '{"texto":}'
        case "es:detectable_format:title":
            return "<<La plaza>>", "La plaza"
        case "es:combination:two_responses":
            return "Uno******Dos", "Uno******Uno"
        case "es:combination:repeat_prompt":
            return params["prompt_to_repeat"] + "\nDe acuerdo.", "De acuerdo."
        case "es:punctuation:no_comma":
            return "Hola mundo", "Hola, mundo"
        case "es:startend:quotation":
            return '"Hola"', "«Hola»"
        case _:
            raise AssertionError(rule)


def compare(a, b, doc_a, doc_b, good, bad):
    texts = [good, bad, "Introducción\n" + good, good + "\nFin.", f"**{good}**", "   "]
    responses = [ModelResponse(text=[text]) for text in texts]
    expected = apply_metric(responses, [doc_a] * len(texts), a.metrics)
    actual = apply_metric(responses, [doc_b] * len(texts), b.metrics)
    for text, ref, result in zip(texts, expected, actual, strict=True):
        assert result == ref, (doc_a.specific, text, ref, result)
    return actual


def test_reglas_aisladas(tasks):
    """Incluye también cada regla reutilizable de las filas mixtas."""
    a, b = tasks
    counts = Counter()
    comparisons = 0
    for doc in a.eval_docs():
        ids = doc.specific["instructions_id_list"]
        for rule, params in zip(ids, doc.specific["kwargs"], strict=True):
            if rule not in b1.INSTRUCTION_DICT_ES:
                continue
            row = {
                "key": doc.specific["key"],
                "prompt": doc.query,
                "instruction_id_list": [rule],
                "kwargs": [params],
            }
            scores = compare(
                a, b, a.formatter(row), b.formatter(row), *examples(rule, params)
            )
            assert scores[0]["inst_level_strict_acc"] == [True], row
            assert scores[1]["inst_level_strict_acc"] == [False], row
            counts[rule] += 1
            comparisons += len(scores)
    assert set(counts) == set(b1.INSTRUCTION_DICT_ES)
    assert counts.total() == 430
    print(f"{counts.total()} instrucciones aisladas, {comparisons} comparaciones")
    for rule, count in sorted(counts.items()):
        print(f"{rule}: {count}")


def test_consignas_completas(tasks):
    """El filtro cambia los índices internos. Emparejamos A y B1 por la clave original."""
    a, b = tasks
    by_key = {d.specific["key"]: d for d in a.eval_docs()}
    docs = b.get_docs()
    assert len(by_key) == 541
    assert len(docs) == 213
    assert {d.specific["key"] for d in docs} == {
        key
        for key, d in by_key.items()
        if set(d.specific["instructions_id_list"]) <= b1.INSTRUCTION_DICT_ES.keys()
    }
    comparisons = 0
    for doc in docs:
        original = by_key[doc.specific["key"]]
        assert original.specific == doc.specific and original.query == doc.query
        first = doc.specific["instructions_id_list"][0]
        pair = examples(first, doc.specific["kwargs"][0])
        comparisons += len(compare(a, b, original, doc, *pair))
    print(f"{len(docs)} consignas completas, {comparisons} comparaciones")
