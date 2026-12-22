"""Count spaCy calls for a complete pass of the ten-text scoring matrix on CPU."""

import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch

import spacy
import torch
from datasets import load_dataset
from langdetect import DetectorFactory
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.multilingual.tasks.ifeval_es import ifeval_es
from lighteval.tasks.tasks.ifeval import instructions_es as es

from auditar_b3 import CORPUS, score


def main():
    if torch.version.cuda is not None:
        raise RuntimeError("Use the CPU environment")
    spacy.require_cpu()
    rows = list(
        load_dataset(
            ifeval_es.hf_repo,
            name="default",
            revision=ifeval_es.hf_revision,
            split="test",
        )
    )
    if len(rows) != 541:
        raise ValueError("Unexpected dataset size")
    calls = Counter()
    original = spacy.language.Language.__call__
    es.load_pipeline("es_core_news_sm")
    es.load_pipeline("xx_sent_ud_sm")
    digest = sha256()

    def counted(pipeline, text, **kwargs):
        calls[pipeline.lang] += 1
        return original(pipeline, text, **kwargs)

    start = process_time()
    with patch.object(spacy.language.Language, "__call__", counted):
        for i, text in enumerate(CORPUS.values()):
            for row in rows if i % 2 == 0 else reversed(rows):
                random.seed(10000 * i + row["key"])
                DetectorFactory.seed = i % 3
                result = score(ifeval_es, row, ModelResponse(text=[text]))
                digest.update(json.dumps(result, sort_keys=True).encode())
    print(
        json.dumps(
            {
                "source": sha256(Path(es.__file__).read_bytes()).hexdigest(),
                "cases": len(CORPUS) * len(rows),
                "calls": dict(calls),
                "total_calls": sum(calls.values()),
                "output_sha256": digest.hexdigest(),
                "cpu_seconds": round(process_time() - start, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
