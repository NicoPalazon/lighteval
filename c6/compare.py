"""Score the saved native generation with both original EleutherAI and C5 on CPU."""

import csv
import hashlib
import json
import random
from importlib.metadata import version
from statistics import mean

import torch
from langdetect import DetectorFactory
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry

from auditar_b3 import load_rows, score
from c6 import DATASET, FORK, MODEL, OUT, REVISION, check_fork
from ifeval_es import DATASET_REVISION


def main():
    check_fork()
    if torch.version.cuda is not None:
        raise RuntimeError("Use CPU-only torch and enable assertions")
    native = json.loads((OUT / "native.json").read_text())
    assert (native["model"], native["revision"], native["lighteval"]) == (
        MODEL,
        REVISION,
        FORK,
    )
    assert (native["seed"], native["language_seed"]) == (1234, 0)
    assert native["enable_thinking"] is False and version("lm-eval") == "0.4.13"
    raw = (OUT / "responses.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == native["responses_sha256"]
    samples = json.loads(raw)
    assert [s["key"] for s in samples] == native["keys"]
    assert len(samples) == len(set(native["keys"])) == 541
    assert sum(len(s["rules"]) for s in samples) == 834
    assert all(s["raw"] == s["response"] for s in samples)
    by_key = {row["key"]: row for row in load_rows()}
    from lm_eval.tasks.ifeval.multilingual.utils import (
        agg_inst_level_acc,
        process_results,
    )

    task = Registry(tasks="ifeval-es", load_multilingual=True).load_tasks()[
        "ifeval-es|0"
    ]
    assert (
        task.dataset_revision
        == DATASET
        == DATASET_REVISION
        == native["dataset_revision"]
    )
    assert set(native["keys"]) == by_key.keys()
    assert len(native["metrics"]) == 4
    assert all(len(seq) == len(samples) for seq in native["metrics"].values())
    decisions = {}
    for name in ["EleutherAI", "C5-CPU"]:
        DetectorFactory.seed = native["language_seed"]
        random.seed(native["seed"])
        results = []
        for sample in samples:
            text = sample["response"]
            row = by_key[sample["key"]]
            assert (
                row["prompt"] == sample["prompt"]
                and row["instruction_id_list"] == sample["rules"]
            )
            result = (
                process_results(row, [text])
                if name == "EleutherAI"
                else score(task.config, row, ModelResponse(text=[text]))
            )
            results.append(result)
        decisions[name] = results
    ref = decisions["EleutherAI"]
    decisions["C5-CUDA-run"] = [
        {k: v[i] for k, v in native["metrics"].items()} for i in range(len(samples))
    ]
    mismatches = [
        {"key": s["key"], **{k: v[i] for k, v in decisions.items()}}
        for i, s in enumerate(samples)
        if not all(v[i] == ref[i] for v in decisions.values())
    ]
    metrics = {}
    for key in ref[0]:
        vals = [r[key] for r in ref]
        aggregation = agg_inst_level_acc if key.startswith("inst_") else mean
        flat = [item for v in vals for item in v] if key.startswith("inst_") else vals
        metrics[key] = {
            "passed": sum(flat),
            "total": len(flat),
            "reference": aggregation(vals),
            "native": native["aggregates"][key],
        }
    report = {
        **{
            k: v
            for k, v in native.items()
            if k not in {"keys", "metrics", "aggregates"}
        },
        "lm_eval": version("lm-eval"),
        "reference_torch": torch.__version__,
        "prompts": len(samples),
        "instructions": sum(len(s["rules"]) for s in samples),
        "types": len({rule for s in samples for rule in s["rules"]}),
        "token_limit_keys": [s["key"] for s in samples if s["hit_limit_without_eos"]],
        "empty_keys": [s["key"] for s in samples if not s["response"].strip()],
        "thinking_tags_in_completion": [
            s["key"]
            for s in samples
            if "<think>" in s["response"] or "</think>" in s["response"]
        ],
        "strict_fail_loose_pass": [
            s["key"]
            for s, v in zip(samples, ref, strict=True)
            if not v["prompt_level_strict_acc"] and v["prompt_level_loose_acc"]
        ],
        "strict_pass_loose_fail": [
            s["key"]
            for s, v in zip(samples, ref, strict=True)
            if v["prompt_level_strict_acc"] and not v["prompt_level_loose_acc"]
        ],
        "metrics": metrics,
        "mismatches": mismatches,
    }
    # Preserve order and repeated rules. No prompt or generated text is exported.
    table = OUT / "c6-decisions.csv"
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        sources = ("EleutherAI", "C5-CUDA-run")
        modes = ("strict", "loose")
        columns = [f"{name}_{mode}" for name in sources for mode in modes]
        writer.writerow(["key", *columns, "token_limit"])
        for i, sample in enumerate(samples):
            marks = []
            for name in sources:
                result = decisions[name][i]
                for mode in modes:
                    rules = result[f"inst_level_{mode}_acc"]
                    assert len(rules) == len(sample["rules"])
                    assert all(rules) == result[f"prompt_level_{mode}_acc"]
                    marks.append("".join("P" if rule else "F" for rule in rules))
            writer.writerow(
                [sample["key"], *marks, int(sample["hit_limit_without_eos"])]
            )
    report["decisions_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
    (OUT / "c6-results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    assert report["types"] == 25 and not report["thinking_tags_in_completion"]
    assert not mismatches, f"See {OUT / 'c6-results.json'} for differences"
    assert all(v["reference"] == v["native"] for v in metrics.values())


if __name__ == "__main__":
    main()
