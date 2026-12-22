"""Compare the native fork, the B3 prototype and pinned EleutherAI on CPU."""

import json
import random
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from langdetect import DetectorFactory
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry
from lighteval.tasks.tasks.ifeval import instructions_es

from auditar_b3 import (
    CORPUS,
    TASKS,
    depth_probe,
    load_rows,
    omitted_fields,
    score,
    sensitivity,
)
from ifeval_es import DATASET_REVISION


def compare(rows, task):
    configs = {**TASKS, "native": task.config}
    results = {name: [] for name in configs}
    coverage = Counter()
    for i, (label, text) in enumerate(CORPUS.items()):
        for row in rows if i % 2 == 0 else reversed(rows):
            response = (
                ModelResponse(text=["unused"], text_post_processed=[text, "ignored"])
                if i % 2
                else ModelResponse(text=[text])
            )
            states = {}
            for name, config in configs.items():
                random.seed(10000 * i + row["key"])
                DetectorFactory.seed = i % 3
                result = score(config, row, response)
                results[name].append(result)
                states[name] = random.getstate()
                if result != results["A"][-1] or states[name] != states["A"]:
                    raise AssertionError(
                        (label, row["key"], name, result, results["A"][-1])
                    )
            coverage.update(row["instruction_id_list"])
        print(label, len(results["native"]), flush=True)

    aggregates = {}
    for name, scores in results.items():
        functions = (
            task.aggregation()
            if name == "native"
            else configs[name].metrics[0].corpus_level_fn
        )
        aggregates[name] = {
            k: float(fn([row[k] for row in scores])) for k, fn in functions.items()
        }
    assert aggregates["A"] == aggregates["B3"] == aggregates["native"]
    assert len(aggregates["native"]) == 4
    return {
        "comparisons": len(results["native"]),
        "instruction_occurrences": sum(coverage.values()),
        "coverage": dict(sorted(coverage.items())),
        "identical_outputs_and_python_rng_state": True,
        "synthetic_aggregates_by_scorer": aggregates,
    }


def edge_cases(rows, task):
    # Reuse the existing two-way audit with the native config in the candidate slot.
    by_key = {row["key"]: row for row in rows}
    with patch.dict(TASKS, {"B3": task.config}):
        omitted = omitted_fields(rows)
        seeded = sensitivity(by_key)
        depths = depth_probe(by_key[2395])
    assert not omitted["incidencias"]
    accepted = omitted["casos"]["iguales"]
    rejected = sum(omitted["rechazados_por_ambos"].values())
    assert (accepted, rejected) == (806, 86)
    pairs = sum(sum(counts.values()) for counts in seeded.values())
    assert pairs == 96
    checks = depths["casos_A_B3"]
    assert all(key.endswith(" / pasa") for key in checks)
    assert sum(checks.values()) == 100
    return {
        "omissions_matching_scores": accepted,
        "omissions_rejected_by_both": rejected,
        "matching_seeded_pairs": pairs,
        "valid_json_depths_accepted": sum(checks.values()),
        "reference_recursion_errors": checks.get("RecursionError / pasa", 0),
    }


def main():
    if not __debug__:
        raise RuntimeError("Run without Python's -O flag to enable validation")
    registry = Registry(tasks="ifeval-es", load_multilingual=True)
    task = registry.load_tasks()["ifeval-es|0"]
    assert task.dataset_revision == DATASET_REVISION
    assert instructions_es.load_pipeline.cache_info().currsize == 0
    rows = load_rows()
    # get_docs shuffles the rows with a fixed seed. Match by the source key.
    docs = {doc.specific["key"]: doc for doc in task.get_docs()}
    assert len(docs) == len(rows) == 541
    for row in rows:
        doc = docs[row["key"]]
        assert doc.query == row["prompt"]
        assert doc.specific["key"] == row["key"]
        assert doc.specific["instructions_id_list"] == row["instruction_id_list"]
        assert doc.specific["kwargs"] == row["kwargs"]
    assert instructions_es.load_pipeline.cache_info().currsize == 0
    path = Path(instructions_es.__file__).resolve().parents[2]
    files = [
        "multilingual/tasks/ifeval_es.py",
        "tasks/ifeval/instructions_es.py",
        "tasks/ifeval/scoring_es.py",
    ]
    report = {
        "dataset": task.dataset_path,
        "revision": DATASET_REVISION,
        "rows_checked": len(rows),
        "registered_without_custom_tasks": True,
        "spacy_pipelines_loaded_during_registration_and_formatting": 0,
        "source_sha256": {
            f: sha256((path / f).read_bytes()).hexdigest() for f in files
        },
        "versions": {
            p: version(p)
            for p in (
                "lighteval",
                "lm-eval",
                "torch",
                "spacy",
                "langdetect",
                "pycountry",
            )
        },
        "fixed_texts": list(CORPUS),
        **compare(rows, task),
        "native_vs_reference_edge_cases": edge_cases(rows, task),
    }
    assert report["comparisons"] == 5410 and report["instruction_occurrences"] == 8340
    output = Path(".cache/native-results.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
