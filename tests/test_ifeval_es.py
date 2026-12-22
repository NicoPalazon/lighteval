"""Pruebas de integración en CPU con respuestas fijas, sin generar texto."""

import json
import random
from pathlib import Path

import pytest
import spacy
import torch
from langdetect import DetectorFactory
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry
from lighteval.tasks.tasks.ifeval.main import IFEvalMetrics, ifeval_metrics

ROOT = Path(__file__).resolve().parents[1]
REF = json.loads((ROOT / "tests/referencia.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def task():
    assert torch.version.cuda is None, "Usá el entorno con PyTorch para CPU"
    spacy.require_cpu()
    registry = Registry(tasks="ifeval-es", custom_tasks=str(ROOT / "ifeval_es.py"))
    return registry.load_tasks()["ifeval-es|0"]


@pytest.fixture(scope="module")
def docs(task):
    return task.get_docs()


def test_registro(task):
    assert task.dataset_path == REF["source"]["dataset"]
    assert task.dataset_revision == REF["source"]["revision"]
    assert task.evaluation_split == ["test"]
    assert task.config.num_fewshots == 0
    assert task.generation_size == 1280
    assert task.metrics[0] is not ifeval_metrics
    assert type(ifeval_metrics.sample_level_fn) is IFEvalMetrics


def test_datos(docs):
    assert len(docs) == 541
    ids = [rule for doc in docs for rule in doc.specific["instructions_id_list"]]
    assert len(ids) == 834 and len(set(ids)) == 25
    assert all(rule.startswith("es:") for rule in ids)
    for doc in docs:
        assert len(doc.specific["instructions_id_list"]) == len(doc.specific["kwargs"])
        assert doc.task_name == "ifeval-es|0" and not doc.fewshot_samples
    print("541 consignas, 834 instrucciones, 25 reglas")


def test_referencia_y_agregacion(task, docs):
    row = REF["doc"]
    (doc,) = [d for d in docs if d.specific["key"] == row["key"]]
    assert doc.query == row["prompt"]
    assert doc.specific["instructions_id_list"] == row["instruction_id_list"]
    assert doc.specific["kwargs"] == row["kwargs"]
    responses = [ModelResponse(text=[case["response"]]) for case in REF["cases"]]
    scores = apply_metric(responses, [doc] * len(responses), task.metrics)
    for case, score in zip(REF["cases"], scores, strict=True):
        print(case["case"], score)
        assert score == case["expected"]
    totals = {k: float(fn([s[k] for s in scores])) for k, fn in task.aggregation().items()}
    assert totals == pytest.approx({
        "prompt_level_strict_acc": 1 / 3,
        "inst_level_strict_acc": 4 / 6,
        "prompt_level_loose_acc": 2 / 3,
        "inst_level_loose_acc": 5 / 6,
    })


@pytest.mark.parametrize(("texto", "pasa"), [
    ("* Sol\n* Luna\n* Mar", True),
    ("- Sol\n- Luna\n- Mar", False),
])
def test_vinetas_espanolas(task, docs, texto, pasa):
    (doc,) = [d for d in docs if d.specific["key"] == 102]
    (score,) = apply_metric([ModelResponse(text=[texto])], [doc], task.metrics)
    assert score["inst_level_strict_acc"] == [pasa]
    assert score["inst_level_loose_acc"] == [pasa]


def test_inicio_de_varias_palabras(task, docs):
    (doc,) = [d for d in docs if d.specific["key"] == 1609]
    texto = (
        '"Fin de semana a la vista.\n\nPodés preguntarle a Sonia si está libre.'
        '\n\nProponé ir a tomar un café.\n\nDale tiempo para decidir."'
    )
    (score,) = apply_metric([ModelResponse(text=[texto])], [doc], task.metrics)
    assert score["inst_level_strict_acc"] == [True, True]
    assert score["inst_level_loose_acc"] == [True, True]


def test_recorrido_completo(task, docs, monkeypatch):
    """Verifica el transporte de datos frente a la llamada directa. No mide un modelo."""
    from lm_eval.tasks.ifeval.multilingual.utils import process_results

    monkeypatch.setattr(DetectorFactory, "seed", 0)
    state = random.getstate()
    texto = "Hoy en la plaza nos espera un día de sol.\n¿Qué te gustaría hacer?"
    try:
        for doc in docs:
            # El id de Lighteval es el índice antes de barajar. key pertenece al dataset.
            row = task.dataset["test"][int(doc.id)]
            assert doc.specific["key"] == row["key"]
            assert doc.query == row["prompt"]
            assert doc.specific["instructions_id_list"] == row["instruction_id_list"]
            assert doc.specific["kwargs"] == row["kwargs"]
            # Las dos rutas empiezan con la misma semilla, incluso en las filas con # y !.
            random.seed(row["key"])
            expected = process_results(row, [texto])
            random.seed(row["key"])
            response = ModelResponse(text=["sin procesar"], text_post_processed=[texto])
            (observed,) = apply_metric([response], [doc], task.metrics)
            assert observed == expected, row["key"]
    finally:
        random.setstate(state)
    print(f"{len(docs)} filas coinciden con la llamada directa a EleutherAI")
