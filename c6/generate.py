"""Run the full IFEval-es dataset using native Lighteval and local Qwen3-4B."""

import hashlib
import json
import random
import time
from functools import partial
from importlib.metadata import version

import torch
from huggingface_hub import snapshot_download
from langdetect import DetectorFactory
from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.model_input import GenerationParameters
from lighteval.models.transformers.transformers_model import TransformersModelConfig
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters

from c6 import DATASET, FORK, MODEL, OUT, REVISION, check_fork

BATCH = 3


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


class FullEvaluation(Pipeline):
    def _compute_metrics(self, sampling_method_responses):
        # Persist exactly what the native pipeline will score, before checking parity.
        (method,) = self.sampling_docs
        docs = self.sampling_docs[method]
        responses = sampling_method_responses[method]
        self.samples = []
        for doc, resp in zip(docs, responses, strict=True):
            ids = [int(t) for t in resp.output_tokens[0]]
            eos = self.eos_token_id
            length = ids.index(eos) if eos in ids else len(ids)
            self.samples.append(
                {
                    "key": doc.specific["key"],
                    "prompt": doc.query,
                    "rules": doc.specific["instructions_id_list"],
                    "raw": resp.text[0],
                    "response": resp.final_text[0],
                    "tokens_excluding_eos": length,
                    "hit_limit_without_eos": length >= 1280 and eos not in ids,
                    "input_token_count": len(resp.input_tokens)
                    - int(resp.padded_tokens_count or 0),
                }
            )
        dump("responses.json", self.samples)
        print("Saved", len(self.samples), "responses", flush=True)
        random.seed(1234)
        DetectorFactory.seed = 0
        super()._compute_metrics(sampling_method_responses)


def main():
    check_fork()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    OUT.mkdir(parents=True, exist_ok=True)
    if any(
        (OUT / name).exists() for name in ("responses.json", "native.json", "cache")
    ):
        raise FileExistsError(f"Move the previous run out of {OUT} first")
    model_dir = snapshot_download(repo_id=MODEL, revision=REVISION)
    print("GPU", torch.cuda.get_device_name(), flush=True)
    config = TransformersModelConfig(
        model_name=model_dir,
        revision=REVISION,
        cache_dir=str(OUT / "cache"),
        device="cuda",
        dtype="bfloat16",
        model_parallel=False,
        batch_size=BATCH,
        override_chat_template=True,
        trust_remote_code=False,
        generation_parameters=GenerationParameters(temperature=0, max_new_tokens=1280),
    )
    tracker = EvaluationTracker(
        output_dir=str(OUT / "logs"),
        push_to_hub=False,
        push_to_tensorboard=False,
    )
    pipeline = FullEvaluation(
        tasks="ifeval-es",
        pipeline_parameters=PipelineParameters(
            launcher_type=ParallelismManager.NONE,
            load_tasks_multilingual=True,
            bootstrap_iters=0,
            remove_reasoning_tags=False,
        ),
        evaluation_tracker=tracker,
        model_config=config,
    )
    model = pipeline.model
    assert model.device.type == "cuda" and model.model.dtype == torch.bfloat16
    assert model.use_chat_template and model.generation_config_dict["temperature"] == 0
    # Bind the official Qwen switch on this tokenizer only. Keep each user prompt intact.
    tok = model.tokenizer
    pipeline.eos_token_id = tok.eos_token_id
    tok.apply_chat_template = partial(tok.apply_chat_template, enable_thinking=False)
    (name,) = pipeline.tasks_dict
    (method,) = pipeline.sampling_docs
    assert pipeline.tasks_dict[name].dataset_revision == DATASET
    docs = list(pipeline.sampling_docs[method])
    assert len(docs) == len({d.specific["key"] for d in docs}) == 541
    ids = [rule for d in docs for rule in d.specific["instructions_id_list"]]
    assert len(set(ids)) == 25 and len(ids) == 834
    for doc in docs:
        assert doc.generation_size == 1280 and not doc.fewshot_samples
        rendered = model.prompt_manager.prepare_prompt(doc)
        assert (
            rendered.endswith("<think>\n\n</think>\n\n")
            and doc.query.rstrip() in rendered
        ), doc.specific["key"]
    print(
        "Selected",
        len(docs),
        "prompts. Verified non-thinking chat template.",
        flush=True,
    )
    cached = any((OUT / "cache").rglob("GENERATIVE.parquet"))
    start = time.monotonic()
    pipeline.evaluate()
    elapsed = time.monotonic() - start
    stats = tracker.metrics_logger.metrics_values[name]
    final = pipeline.get_results()["results"][name.replace("|", ":")]
    assert len(stats) == 4 and all(len(seq) == len(docs) for seq in stats.values())
    dump(
        "native.json",
        {
            "model": MODEL,
            "revision": REVISION,
            "lighteval": FORK,
            "dataset_revision": DATASET,
            "gpu": torch.cuda.get_device_name(),
            "dtype": "bfloat16",
            "enable_thinking": False,
            "decoding": "greedy",
            "few_shots": 0,
            "max_new_tokens": 1280,
            "batch_size": BATCH,
            "seed": 1234,
            "language_seed": 0,
            "pipeline_seconds_this_run": round(elapsed, 2),
            "cache_present_at_start": cached,
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            "packages": {
                pkg: version(pkg)
                for pkg in (
                    "torch",
                    "transformers",
                    "accelerate",
                    "spacy",
                    "langdetect",
                )
            },
            "keys": [d.specific["key"] for d in docs],
            "metrics": dict(stats),
            "aggregates": {k: float(final[k]) for k in stats},
            "responses_sha256": hashlib.sha256(
                (OUT / "responses.json").read_bytes()
            ).hexdigest(),
        },
    )
    print("Native results", dict(final), flush=True)
    tracker.save()


if __name__ == "__main__":
    main()
