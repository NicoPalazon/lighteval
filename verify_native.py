"""Compare the native fork, the B3 prototype and pinned EleutherAI on CPU."""

import json
import random
import runpy
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean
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
    from lm_eval.tasks.ifeval.multilingual.utils import (
        agg_inst_level_acc,
        process_results,
    )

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
                result = (
                    process_results(row, [response.final_text[0]])
                    if name == "A"
                    else score(config, row, response)
                )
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
        if name == "A":
            aggregates[name] = {
                key: (agg_inst_level_acc if key.startswith("inst_") else mean)(
                    [item[key] for item in scores]
                )
                for key in scores[0]
            }
            continue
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


def directed_checks(rows, task, test_path):
    from langdetect import PROFILES_DIRECTORY, detect
    from lm_eval.tasks.ifeval.multilingual.utils import process_results

    configs = {**TASKS, "native": task.config}
    by_key = {row["key"]: row for row in rows}
    DetectorFactory.seed = 0

    def sequence(examples, seed):
        outputs = {}
        for name, config in configs.items():
            random.seed(seed)
            results = [
                process_results(row, [text])
                if name == "A"
                else score(config, row, ModelResponse(text=[text]))
                for row, text in examples
            ]
            outputs[name] = (results, random.getstate())
        assert outputs["A"] == outputs["B3"] == outputs["native"], (seed, examples)
        return outputs["A"][0]

    # Read the same examples used by the native tests in the pinned checkout.
    cases = runpy.run_path(str(test_path))["CASES"]
    assert {"es:" + suffix for suffix in cases} == set(
        instructions_es.INSTRUCTION_DICT_ES
    )
    for suffix, (params, good, bad) in cases.items():
        row = {
            "key": 1,
            "prompt": "Prueba",
            "instruction_id_list": ["es:" + suffix],
            "kwargs": [params],
        }
        for text, expected in ((good, True), (bad, False)):
            (result,) = sequence([(row, text)], 0)
            assert result["inst_level_strict_acc"] == [expected], suffix

    keys = [1000, 1005, 1021, 1122, 1129, 1040, 1019, 2395]
    shuffled = keys.copy()
    random.Random(87).shuffle(shuffled)
    for order in (keys, shuffled, keys[::-1]):
        for seed in (0, 1, 42):
            sequence(
                [
                    (by_key[k], "yyyyyy" if k in (1122, 1129) else "la plaza")
                    for k in order
                ],
                seed,
            )

    targets = {
        params["language"]
        for row in rows
        for rule, params in zip(row["instruction_id_list"], row["kwargs"], strict=True)
        if rule == "es:language:response_language"
    }
    # Inspect the installed profiles independently of the implementation under test.
    factory = DetectorFactory()
    factory.load_profile(PROFILES_DIRECTORY)
    languages = set(factory.get_lang_list())
    assert targets - languages == {"gl", "eu", "sr"}
    probes = {
        3063: (
            "gl",
            "Gústame moito pasear pola beira do mar cando vai bo tempo e os meus amigos veñen comigo.",
        ),
        3191: (
            "eu",
            "Egun on, gaur eguraldi ona egiten du eta lagunekin mendira joango gara.",
        ),
        3335: (
            "sr",
            "Данас је диван дан и желим да идем у шетњу са својим пријатељима.",
        ),
    }
    observed = {}
    for key, (language, text) in probes.items():
        row = by_key[key]
        idx = row["instruction_id_list"].index("es:language:response_language")
        assert row["kwargs"][idx]["language"] == language
        normal, digits = sequence([(row, text), (row, "12345")], 0)
        assert (
            not normal["inst_level_strict_acc"][idx]
            and digits["inst_level_strict_acc"][idx]
        )
        observed[key] = {
            "requested": language,
            "detected": detect(text),
            "strict_language_check": False,
            "digits_only": True,
        }
    return {
        "positive_and_negative_cases_matched": 2 * len(cases),
        "order_checks": {
            "sequences": 9,
            "responses_per_sequence": len(keys),
            "final_random_state_matched": True,
        },
        "target_languages": len(targets),
        "installed_profiles": len(languages),
        "missing_profiles": observed,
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
    assert checks["pasa / pasa"] >= 2 and checks["RecursionError / RecursionError"] > 0
    assert all(set(key.split(" / ")) <= {"pasa", "RecursionError"} for key in checks)
    assert sum(checks.values()) == 100
    return {
        "omissions_matching_scores": accepted,
        "omissions_rejected_by_both": rejected,
        "matching_seeded_pairs": pairs,
        "json_depths_reference_vs_native": checks,
        "json_depths_with_different_outcomes": depths["profundidades_distintas"],
        "recursion_limit": depths["limite"],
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
        "directed_checks": directed_checks(
            rows, task, path.parents[2] / "tests/unit/tasks/test_ifeval_es.py"
        ),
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
