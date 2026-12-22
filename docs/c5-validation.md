# Spanish IFEval after the cross-language review

[Native implementation](https://github.com/NicoPalazon/lighteval/tree/a46f1975df64ab7a004246277b14b67f9cccee08) · [Native tests](https://github.com/NicoPalazon/lighteval/blob/a46f1975df64ab7a004246277b14b67f9cccee08/tests/unit/tasks/test_ifeval_es.py) · [CPU results and source hashes](c5-results.json) · [Earlier C4 baseline](native-validation.md) · [Cross-language probes](../compare_language_behavior.py)

The implementation preserves EleutherAI's Spanish scoring semantics under synchronized evaluation conditions in the cases tested. The comparison uses identical input text, instruction parameters, Python random state and language detection seeds. Known differences in detector defaults, setup errors and exceptional inputs are documented below. The test inputs are fixed responses. These results do not measure a generative model's performance.

For the follow-up using 541 responses generated with Qwen3-4B, see [C6](c6-validation.md).

## What the existing languages do

The [French contribution](https://github.com/huggingface/lighteval/pull/505) registers its own prompts and dataset. Its [configuration](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/tasks/multilingual/tasks/french.py#L81-L93) uses the same `ifeval_metrics` object as [English](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/tasks/tasks/ifeval/main.py). There is no French rule registry. We ran both configurations over the same 541 English rows and three fixed texts. All 1,623 results matched. The French dataset endpoint returned HTTP 401. These checks isolate scoring behavior and make no claim about coverage of French prompts.

The Spanish task reuses 12 checker classes directly, the prompt formatter, eight loose variants and the four native aggregations. It preserves the Spanish identifiers and adapts checks where the [Spanish reference](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual) requires different behavior. The following probes use synthetic inputs and equivalent rule identifiers.

| Probe | English and French | Spanish native |
|---|---|---|
| JSON after an introductory line | Strict fails, loose passes | Same |
| Two hyphen bullets when two are required | Pass | Fail. The Spanish checker counts asterisks. |
| `Sí.` for a constrained response | Fail | Pass |
| `sol sol` with keyword `sol` and `less than` 2 | Fail | Pass. Spanish includes equality for that comparison. |
| `la plaza` with target `es` | Pass at detector seed 0, fail at 1 | Same |
| `12345` with target `es` | Pass as undetectable | Same |
| Missing target language, `12345` | Draw a fallback language, accept undetectable input | Reject the missing parameter before detection, as in EleutherAI's Spanish task |
| Simulated profile loading failure | Log the exception and award credit | Raise the exception |
| 2,000 nested JSON arrays | `RecursionError` | Same |

## Defaults, errors and exceptional inputs

- **Language detection.** C5 calls `langdetect.detect` with the caller's settings, like English, French and EleutherAI. No task-specific seed is installed. Short strings can give different answers between unseeded runs. The earlier C4 task and the B3 prototype use a private seed of 0 when the caller supplies none. For comparisons, set `langdetect.DetectorFactory.seed` explicitly in each process. Setting Python's `random.seed` alone is insufficient.
- **Detector failures.** EleutherAI and the English and French checkers catch `LangDetectException` broadly. C5 accepts `CantDetectError` as undetectable text. Other detector exceptions surface as setup errors. `langdetect` 1.0.9 has no profiles for Galician, Basque or Serbian (keys 3063, 3191 and 3335). We preserve the requested languages.
- **Random fallback values.** English and French reuse each checker between modes. The Spanish reference rebuilds the checkers after the strict pass. On keys 1122 and 1129 a replacement letter can change between passes. Use identical random state and evaluation order when comparing scores. Nine sequences of eight prompts matched with a single seed per sequence.
- **Missing parameters.** Both native Spanish and the reference scored 806 single-field omissions identically and rejected the other 86. Rejection means that both raised an error. This check does not require identical exception classes or messages.
- **JSON.** All three native languages use Lighteval's shared parser. Of 100 valid nesting depths, Spanish and EleutherAI both accepted 80 and both raised `RecursionError` at 18. Only the native task raised at depths 982 and 983 in this run. The active call stack changes the failure boundary. These exceptions are separate from incorrect answers. Only the historical B3 prototype uses an iterative fallback.

## Inspect AI

The [English adapter](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/tasks/tasks/ifeval/main.py#L159-L233) reports strict and loose prompt accuracy. The Spanish Python adapter exposes those same two scores. With an introduction followed by valid JSON, both returned strict 0 and loose 1. The [compatibility suite](../tests/test_b3_compat.py) also checked the Spanish metadata and prompt scores on all 541 rows using one fixed response and ran a mock example for key 1040. The French task has no Inspect adapter.

The [Inspect task builder](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/main_inspect.py#L48-L91) does not forward `hf_revision` or `generation_size` from the native task. The [Inspect CLI](https://github.com/huggingface/lighteval/blob/b97a6533bec22c4184b88526366fdf5d73d502c9/src/lighteval/main_inspect.py#L438) disables multilingual discovery. The native task pins the dataset, sets the 1,280-token budget and reports all four metrics. The `tasks inspect` command previews dataset records and does not evaluate a model.

## CPU results

- The [three-way run](../verify_native.py) matched on 5,410 prompt and response pairs, 8,340 instruction occurrences per mode and all four aggregates. The 50 directed examples and 96 seed probes matched. Only the Spanish checker source hash changed in the JSON report relative to C4.
- 54 tests passed for the native task, registry and dependencies, including the 40 Spanish tests. Six compatibility tests and 110 prototype tests passed separately. The prototype emitted two Python deprecation warnings. `make quality` passed.
- The standalone CPU environment had no `lm-eval`. Each row below ran the complete Spanish test module in a fresh process. In the partial cases we simulated unavailable packages by setting their `sys.modules` entries to `None` before pytest started.

| Available spaCy packages | Passed | Skipped | Failed |
|---|---:|---:|---:|
| Both | 40 | 0 | 0 |
| `es_core_news_sm` only | 38 | 2 | 0 |
| `xx_sent_ud_sm` only | 37 | 3 | 0 |
| Neither | 36 | 4 | 0 |

Only the tests skip when required models are unavailable. The task checks for the packages needed by each row, and missing packages raise a setup error. The sentence-count test requires both packages because the language detector selects the pipeline.

## Reproduction

Run the [prototype setup](../README.md#score-a-hand-written-response) first. It prepares the reference environment, the verified model wheels and NLTK data. From the root of the `codex/c4-validation` checkout, use a fresh shell and an unused sibling directory for the fork. This second virtual environment keeps the prototype's installation intact.

```bash
source ./cpu.sh
git clone --branch codex/ifeval-es https://github.com/NicoPalazon/lighteval.git ../lighteval-native
fork="$(cd ../lighteval-native && pwd)"
git -C "$fork" checkout a46f1975df64ab7a004246277b14b67f9cccee08
uv venv --python 3.11.15 "$fork/.venv"
source "$fork/.venv/bin/activate"
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
uv pip install -r requirements.lock 'torch==2.10.0+cpu' -e "${fork}[dev,multilingual,extended_tasks]" 'langcodes[data]' \
    'ruff==0.11.10' 'emoji==2.16.0' .cache/spacy/*.whl
uv pip check
lighteval tasks inspect ifeval-es --load-multilingual --num-samples 1
curl -fsSL https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl -o .cache/en.jsonl
export HF_HUB_OFFLINE=1
python comparar_en_fr.py
python compare_language_behavior.py
python verify_native.py
diff -u docs/c5-results.json .cache/native-results.json
IFEVAL_ES_NATIVE=1 python -m pytest -q tests/test_b3_compat.py
(
  cd "$fork"
  python -m pytest -q tests/unit/tasks/test_ifeval_es.py tests/unit/tasks/test_registry.py tests/test_dependencies.py
  make quality
)
```

If the Inspect dataset cache is empty, allow the first compatibility run to access the Hub by setting `HF_HUB_OFFLINE=0` for that command.

The detector probes deliberately trigger error logging for digits and a simulated broken profile. The assertions distinguish these cases. Exact JSON cutoff depths can vary with Python and the call stack.
