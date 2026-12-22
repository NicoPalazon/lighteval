# C6 · Spanish IFEval with Qwen3-4B

[Results and settings](c6-results.json) · [Decisions by prompt](c6-decisions.csv) · [Native task](https://github.com/NicoPalazon/lighteval/tree/a46f1975df64ab7a004246277b14b67f9cccee08) · [C5 fixed responses and limitations](c5-validation.md)

The native Lighteval pipeline and EleutherAI agreed on every decision for one Qwen3-4B response per prompt in the complete [BSC-LT/IFEval_es test split](https://huggingface.co/datasets/BSC-LT/IFEval_es/tree/9d595fc42ac6df86998633aaa79c2ab17dfb1851). The comparison covers 25 instruction types. Both scorers saw the same 541 responses in the same order with synchronized seeds.

| Metric | Passed | Lighteval | EleutherAI |
|---|---:|---:|---:|
| Prompt, strict | 409 / 541 | 75.60% | 75.60% |
| Instruction, strict | 692 / 834 | 82.97% | 82.97% |
| Prompt, loose | 422 / 541 | 78.00% | 78.00% |
| Instruction, loose | 707 / 834 | 84.77% | 84.77% |

The percentages measure model performance in this run. Scorer agreement was **2,750 out of 2,750** decisions, counting 541 prompt results and 834 individual instruction results in each mode. The four aggregates also matched before rounding. A prompt passes if all its instructions pass. The instruction average counts each occurrence, including repeated rules.

## What ran

1. [Generate](../c6/generate.py) uses the native multilingual `ifeval-es` task and the Transformers backend with [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c). The run used an RTX 5070 Ti, BF16, batch size 3, zero shots, greedy decoding and up to 1,280 new tokens. We passed `enable_thinking=False` to the tokenizer and checked the chat template on every prompt. The check allows trailing whitespace to be trimmed during formatting. The dataset rows stay unchanged.
2. A small Pipeline subclass saves the responses just before native scoring. The original and scored text matched for every response. Generation and native evaluation took 1,712.76 seconds and peaked at 10.56 GiB allocated by PyTorch. There was no response cache at startup.
3. [Compare](../c6/compare.py) checks the response file hash, prompt keys, texts and instruction order against the pinned split. It calls EleutherAI's unmodified [multilingual process_results](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual/utils.py) from `lm-eval==0.4.13` and replays the native scorer on CPU. It compares both with the original pipeline results, then recomputes prompt means and uses EleutherAI's instruction aggregation.
4. Each scoring pass starts with Python seed 1234 and `langdetect.DetectorFactory.seed = 0`. The seeds are set once per pass. The CSV preserves scoring order because random draws in earlier rows can affect later rows.

## What to watch for

- Twenty completions reached the token limit without an end token. They are included in all scores. None were empty or contained thinking tags.
- Fourteen prompts failed strict and passed loose. Key **1129** went the other way. The Spanish reference treats the requested `!` as an invalid letter and draws a replacement separately for each pass. Both scorers recorded `PP` then `FP`. This is a reference behavior, even though the response contained eight literal exclamation marks.
- These results establish agreement for the saved inputs and scoring conditions. Different hardware or dependencies can change generated text. Unseeded language detection, missing profiles, malformed inputs and extremely deep JSON are covered separately in [C5](c5-validation.md). C6 exercises the native pipeline only. The Inspect AI adapter exposes two prompt metrics.

## Audit the published results without a model

From the validation checkout, run the standard-library test with Python 3.11.

```bash
python tests/test_c6_results.py
```

The [CSV](c6-decisions.csv) has one row per dataset key. Each `P` or `F` represents a pass or failure in dataset instruction order. The `C5-CUDA-run` columns come from the native pipeline during the CUDA generation run. The `EleutherAI` columns come from the CPU replay. The test verifies the CSV hash, checks both sets of decisions, reconstructs all four scores and checks the mode changes and token-limit flags against the [JSON](c6-results.json).

The public artifacts contain decisions and metadata. The raw prompts, completions and model weights remain local. This audit checks consistency of the recorded results. To run the scoring code on new responses, follow the steps below.

## Reproduce the comparison

Start with the [C5 setup](c5-validation.md#reproduction) through the native `lighteval tasks inspect` command. This creates the CPU environment at `../lighteval-native/.venv`, checks out the tested fork commit and caches the dataset and spaCy wheels. Use a fresh shell in the validation checkout for the CUDA step. The commands assume Linux, a compatible NVIDIA driver and BF16 support.

### Generate once on CUDA

```bash
fork="$(cd ../lighteval-native && pwd)"
uv venv --python 3.11.15 .cache/c6-gpu
source .cache/c6-gpu/bin/activate
export HF_HOME="$PWD/.cache/huggingface" NLTK_DATA="$PWD/.cache/nltk_data"
export CUDA_VISIBLE_DEVICES=0 ACCELERATE_USE_CPU=false TOKENIZERS_PARALLELISM=false
uv pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.10.0+cu130'
uv pip install -e "${fork}[multilingual,extended_tasks]" 'langcodes[data]' \
  'torch==2.10.0+cu130' 'transformers==5.27.1' 'accelerate==1.16.0' \
  'spacy==3.8.21' 'langdetect==1.0.9' 'datasets==5.2.0' \
  .cache/spacy/es_core_news_sm-*.whl .cache/spacy/xx_sent_ud_sm-*.whl
uv pip check
python -m c6.generate
```

The script downloads the pinned snapshot on first use. It saves `responses.json` and `native.json` in the ignored `.cache/c6/` directory. Move any existing run to a separate directory before generating again. The SHA-256 in the published report identifies the original response file, including its formatting and order.

### Compare the same responses on CPU

From the validation checkout in a fresh shell, use the CPU environment containing the editable native fork and the three spaCy packages required by EleutherAI.

```bash
source ./cpu.sh
source ../lighteval-native/.venv/bin/activate
HF_HUB_OFFLINE=1 python -m c6.compare
```

The comparison exits with an error on disagreements. Inspect `.cache/c6/c6-results.json` and `.cache/c6/c6-decisions.csv` for the new run. The published report is left untouched. A different response hash across runs calls for comparing both scorers on the new texts before interpreting any score change.
