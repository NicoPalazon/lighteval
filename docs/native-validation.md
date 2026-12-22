# Native Spanish IFEval validation

[English README](../README.md) · [Machine-readable report](native-results.json) · [Native implementation](https://github.com/NicoPalazon/lighteval/tree/59a6456c35619cceb4f35d12460266cc083aba36) · [Native tests](https://github.com/NicoPalazon/lighteval/blob/59a6456c35619cceb4f35d12460266cc083aba36/tests/unit/tasks/test_ifeval_es.py)

## What matched

[verify_native.py](../verify_native.py) loaded `ifeval-es` through Lighteval's multilingual registry without a custom task file. It verified the prompt, original key, ordered instruction IDs and parameters of every formatted row against the pinned dataset. Lighteval shuffles the documents, so the comparison joins them by key. The Spanish scorer loaded zero spaCy pipelines during registration and formatting.

Each of the 541 original rows received the same [ten fixed responses](../auditar_b3.py) in three scorers. A calls the unmodified [EleutherAI implementation](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual). B3 is the local prototype. The third scorer is the registered fork task. We reset the Python and language-detection seeds before each scorer, alternate direct and post-processed model outputs, and compare the resulting Python random state as well as the judgments.

| Check | Result |
|---|---|
| Input records and instruction types | 541 rows, 834 instructions per pass, 25 types |
| Four outputs per prompt and response pair | 5,410 of 5,410 matched across all three scorers |
| Per-instruction decisions | 8,340 occurrences in each of strict and loose mode |
| Four aggregate metrics | Identical in all three scorers |
| Three seed-sensitive prompts with 32 seeds each | 96 of 96 matched the reference |
| Single-field omissions on copies of instructions | 806 matching scores and 86 rejections by both scorers |
| Valid JSON at 100 depths | Native accepted all 100. The reference raised 18 recursion errors in this run. |

The aggregates in [the report](native-results.json) summarize fixed diagnostic inputs. They are useful for a regression test and do not characterize any generative model. There has been no model-generated benchmark run. Matching results on this corpus do not imply exact equivalence on all possible responses. Default language seeding and deep JSON handling are intentional departures from the reference. The recursion boundary depends on Python's call stack.

## Additional checks

| Test | Result | What it exercises |
|---|---|---|
| [Native task tests](https://github.com/NicoPalazon/lighteval/blob/59a6456c35619cceb4f35d12460266cc083aba36/tests/unit/tasks/test_ifeval_es.py) | 32 passed | Run in a separate CPU environment without `lm-eval` or the Catalan spaCy model |
| Native tests plus upstream registry and dependency tests | 46 passed | Includes the same 32 task tests. The rest check discovery and dependency handling. |
| [Compatibility tests](../tests/test_b3_compat.py) against the native task | 6 passed | Includes Inspect AI prompt scores and metadata on all 541 rows and an end-to-end mock response for key 1040 |
| [English and French comparison](../comparar_en_fr.py) | 1,623 identical results | Both configurations used the same 541 English rows and three fixed responses. This isolates the scorer. Access to the configured French dataset returned HTTP 401. |
| Prototype suite against the pinned upstream checkout | 110 passed | Includes the reference, intermediate tasks, edge cases and compatibility tests |
| Fork style checks | Passed | `make quality` and the repository pre-commit hooks on the changed files |

The Inspect AI check uses the Python adapter. The [upstream Inspect CLI](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/main_inspect.py#L438) disables multilingual loading. The adapter's dataset loader also omits the revision, so the test checks the rows themselves. This is a targeted CPU test suite. It does not cover all upstream tests or GPU backends.

## Reproduce the comparison

Run the [prototype setup](../README.md#score-a-hand-written-response) first. It prepares the reference environment, the verified model wheels and NLTK data. From the root of this repository, use a fresh shell and an unused sibling directory for the fork. This second virtual environment keeps the prototype's installation intact.

```bash
source ./cpu.sh
git clone --branch codex/ifeval-es https://github.com/NicoPalazon/lighteval.git ../lighteval-ifeval-es-fork
fork="$(cd ../lighteval-ifeval-es-fork && pwd)"
git -C "$fork" checkout 59a6456c35619cceb4f35d12460266cc083aba36
uv venv --python 3.11.15 "$fork/.venv"
source "$fork/.venv/bin/activate"
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
uv pip install -r requirements.lock 'torch==2.10.0+cpu' -e "${fork}[dev,multilingual]" \
    'ruff==0.11.10' 'emoji==2.16.0' .cache/spacy/*.whl
uv pip check
lighteval tasks inspect ifeval-es --load-multilingual --num-samples 1
curl -fsSL https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl -o .cache/en.jsonl
export HF_HUB_OFFLINE=1
python verify_native.py
IFEVAL_ES_NATIVE=1 python -m pytest -q tests/test_b3_compat.py
python comparar_en_fr.py
(
  cd "$fork"
  python -m pytest -q tests/unit/tasks/test_ifeval_es.py tests/unit/tasks/test_registry.py tests/test_dependencies.py
  make quality
)
```

The comparison stops on a mismatch. It writes `.cache/native-results.json` after the checks pass. Compare source hashes, coverage and aggregates with [the recorded run](native-results.json). If the Hub cache is empty for the unpinned Inspect loader, allow it to download the Spanish dataset on the first run. No access token or external inference service is required.

To repeat the native-only check, use the separate environment in the [native installation instructions](../README.md#inspect-the-native-task), install `pytest`, then run `python -m pytest -q tests/unit/tasks/test_ifeval_es.py` from the fork. The optional multilingual dependencies include `language-data` for task discovery. The optional extended task dependencies include `ijson` for the deep JSON fallback.
