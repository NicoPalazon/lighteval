"""Corregir una respuesta escrita a mano por su clave del dataset, sin generación."""

import argparse
import random
from pathlib import Path

from langdetect import DetectorFactory
from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", type=int, help="Clave original de la consigna")
    parser.add_argument("respuesta", help="Texto completo que se quiere corregir")
    args = parser.parse_args()
    config = Path(__file__).with_name("ifeval_es_b3.py")
    task = Registry(tasks="ifeval-es-b3", custom_tasks=str(config)).load_tasks()[
        "ifeval-es-b3|0"
    ]
    doc = next((d for d in task.get_docs() if d.specific["key"] == args.key), None)
    if doc is None:
        parser.error(f"No existe la clave {args.key} en el dataset")

    # Semillas locales para que el ejemplo sea reproducible.
    random.seed(0)
    DetectorFactory.seed = 0
    (score,) = apply_metric([ModelResponse(text=[args.respuesta])], [doc], task.metrics)
    print(f"\nConsigna {args.key}\n{doc.query}\n\nRespuesta\n{args.respuesta}\n")
    for i, (rule, params) in enumerate(
        zip(doc.specific["instructions_id_list"], doc.specific["kwargs"], strict=True)
    ):
        active = {k: v for k, v in params.items() if v}
        strict = score["inst_level_strict_acc"][i]
        loose = score["inst_level_loose_acc"][i]
        print(f"{i + 1}. {rule} {active}  strict={strict}  loose={loose}")
    print(
        f"Consigna completa  strict={score['prompt_level_strict_acc']}  loose={score['prompt_level_loose_acc']}"
    )


if __name__ == "__main__":
    main()
