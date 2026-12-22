"""Aislar el efecto de cambiar la tarea manteniendo fijas las filas de google/IFEval."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch
from langdetect import DetectorFactory
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.multilingual.tasks.french import ifeval_fr_task
from lighteval.tasks.tasks.ifeval.instructions_registry import INSTRUCTION_DICT
from lighteval.tasks.tasks.ifeval.main import ifeval

SHA256 = "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"
TEXTS = (
    "this is an example of a sentence written in english.",
    "cette phrase est écrite en français pour vérifier la langue de la réponse.",
    'Introduction\n{"ville":"Paris"}',
)


def score(task, row, text):
    random.seed(0)
    doc = task.prompt_function(row, task_name=task.name)
    (result,) = apply_metric([ModelResponse(text=[text])], [doc], task.metrics)
    return doc.query, doc.specific, result


def main():
    if torch.version.cuda is not None:
        raise RuntimeError("Usá el entorno CPU del proyecto")
    data = Path(".cache/en.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Revisá la revisión de google/IFEval")
    rows = [json.loads(line) for line in data.splitlines()]
    rules = Counter(rule for row in rows for rule in row["instruction_id_list"])
    assert rules.keys() == INSTRUCTION_DICT.keys()
    assert ifeval.metrics[0] is ifeval_fr_task.metrics[0]
    DetectorFactory.seed = 0
    for row in rows:
        for text in TEXTS:
            english = score(ifeval, row, text)
            french = score(ifeval_fr_task, row, text)
            assert english == french, (row["key"], text, english, french)
    print(
        f"google/IFEval · {len(rows)} filas · {len(rules)} reglas · "
        f"{sum(rules.values())} instrucciones · {len(rows) * len(TEXTS)} coincidencias"
    )


if __name__ == "__main__":
    main()
