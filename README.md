# Spanish IFEval for Lighteval

[Español](README.es.md) · [Native task](https://github.com/NicoPalazon/lighteval/blob/a46f1975df64ab7a004246277b14b67f9cccee08/src/lighteval/tasks/multilingual/tasks/ifeval_es.py) · [C5 validation](docs/c5-validation.md) · [C5 results](docs/c5-results.json) · [C4 baseline](docs/native-validation.md)

Evaluate Spanish instruction following with [BSC-LT/IFEval_es](https://huggingface.co/datasets/BSC-LT/IFEval_es/tree/9d595fc42ac6df86998633aaa79c2ab17dfb1851). The test split has **541 prompts, 834 instruction occurrences and 25 instruction types**. Each prompt has one or more rules, such as a limit on uppercase words or a requirement to return valid JSON.

The [Lighteval fork](https://github.com/NicoPalazon/lighteval/tree/a46f1975df64ab7a004246277b14b67f9cccee08) registers `ifeval-es` as a built-in multilingual task. This separate `codex/c4-validation` branch preserves the prototype history, the reference wrapper and the comparison tools. The native implementation is on the fork branch and has not been merged upstream.

The installation commands below pin the C5 implementation. To compare the scores with EleutherAI, follow the [CPU validation instructions](docs/c5-validation.md#reproduction).

## Inspect the native task

From a fresh Python 3.11 environment with [uv](https://github.com/astral-sh/uv), run these commands in Bash. The first download requires network access. The scorer works without `lm-eval`.

```bash
git clone --branch codex/ifeval-es https://github.com/NicoPalazon/lighteval.git lighteval-es
cd lighteval-es
git checkout a46f1975df64ab7a004246277b14b67f9cccee08
uv venv --python 3.11
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES="" ACCELERATE_USE_CPU=true
uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
uv pip install -e '.[multilingual,extended_tasks]' 'langcodes[data]' 'torch==2.10.0+cpu' 'spacy==3.8.21'
for model in es_core_news_sm xx_sent_ud_sm; do
  uv pip install "https://github.com/explosion/spacy-models/releases/download/${model}-3.8.0/${model}-3.8.0-py3-none-any.whl"
done
python -c 'from lighteval.tasks.tasks.ifeval.instructions_es import load_pipeline; load_pipeline("es_core_news_sm"); load_pipeline("xx_sent_ud_sm")'
lighteval tasks inspect ifeval-es --load-multilingual --num-samples 1
```

The last command displays one dataset row. It does not generate or score a response. Native generation backends such as `accelerate` use the separate flag `--load-tasks-multilingual`. For comparison with the [reference configuration](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual/ifeval_es.yaml), use zero-shot greedy decoding and a budget of 1,280 new tokens.

## Score a hand-written response

To explore the rules without running a generative model, use this repository's standalone B3 task. Start a new shell in an empty working directory. Skip the first two commands if you already have the validation branch checked out. You need Bash, Git, uv, curl, tar and sha256sum. If you already have a Lighteval checkout containing [the base commit](https://github.com/huggingface/lighteval/tree/b97a6533bec22c4184b88526366fdf5d73d502c9), pass its path to `preparar.sh` and skip the upstream clone.

```bash
git clone --single-branch --branch codex/c4-validation https://github.com/NicoPalazon/lighteval.git ifeval-validation
cd ifeval-validation
git clone https://github.com/huggingface/lighteval.git ../lighteval
bash preparar.sh ../lighteval
source ./cpu.sh
lighteval tasks inspect ifeval-es-b3 --custom-tasks ./ifeval_es_b3.py --num-samples 1
python ejemplo_b3.py 1040 $'Presentación\n"Samuel Gil. Experiencia en VENTAS."'
```

The setup script installs an archived copy of the pinned upstream revision, PyTorch for CPU, the reference scorer and three verified spaCy model wheels. The Catalan model is needed because EleutherAI imports its multilingual registry. The native fork needs only the Spanish and multilingual sentence models.

For prompt 1040, the introductory line sits outside the quotation marks.

| Check | Strict | Loose |
|---|---|---|
| At most 10 uppercase words, following the reference's inclusive comparison | Pass | Pass |
| At least one uppercase word | Pass | Pass |
| Entire response enclosed in double quotes | Fail | Pass |
| Whole prompt | Fail | Pass |

Strict scoring checks the original response. Loose scoring tries up to eight variants per instruction, including the original and a version without the first line. Different instructions may pass on different variants. The prompt passes when all instructions pass. Prompt accuracy weights each prompt once. Instruction accuracy weights each occurrence once, even when a rule appears twice in a prompt.

## What was verified

The [three-way comparison](verify_native.py) uses the same fixed texts and synchronized Python and language-detection seeds. The fork, B3 and EleutherAI agreed on all four outputs for **5,410 cases** and on the four aggregate metrics. These synthetic inputs test the scorer. The numbers do not measure a model's quality.

| Evidence | Scope |
|---|---|
| [C5 report](docs/c5-results.json) | All 541 rows × 10 texts, 8,340 instruction occurrences, code hashes, aggregates and edge cases |
| [Native unit tests](https://github.com/NicoPalazon/lighteval/blob/a46f1975df64ab7a004246277b14b67f9cccee08/tests/unit/tasks/test_ifeval_es.py) | Passing and failing examples for each of the 25 types, scoring order, registry and isolation |
| [C4 spaCy measurements](docs/spacy-results.json) | 5,535 calls before and 3,029 after caching within a response, with identical score hashes |
| [Compatibility checks](tests/test_b3_compat.py) | Response preprocessing, aggregation, native metrics and the Inspect AI adapter |
| [Reference examples](tests/referencia.json) | Three hand-written responses to prompt 2395 with expected per-rule results |
| [Original prototype audit](docs/auditoria_b3.md) · [follow-up](docs/robustez_b3.md) | Historical diagnostics, remediation, and controlled English/French comparisons in Spanish |

Run the prototype tests after caching the Spanish dataset.

```bash
source ./cpu.sh
HF_HUB_OFFLINE=1 python -m pytest -q
HF_HUB_OFFLINE=1 python auditar_b3.py
```

[Reproduce the native comparison](docs/c5-validation.md#reproduction) in a separate environment. Registering the reference wrapper as a custom task alongside the native task would cause a name collision. The comparison script loads the native task via the registry and calls EleutherAI directly for the main comparison.

## Implementation history

| Stage | Task | Coverage | Scoring |
|---|---|---|---|
| [A](ifeval_es.py) | `ifeval-es` | 541 prompts | Original EleutherAI scorer |
| [B1](ifeval_es_b1.py) | `ifeval-es-b1` | 213 prompts | 12 compatible Lighteval checkers |
| [B2](ifeval_es_b2.py) | `ifeval-es-b2` | 365 prompts | B1 plus [seven adaptations](instructions_es.py) |
| [B3](ifeval_es_b3.py) | `ifeval-es-b3` | 541 prompts | 17 B2 classes, two extended classes and [six Spanish rules](instructions_es_b3.py) |
| [Native](https://github.com/NicoPalazon/lighteval/tree/a46f1975df64ab7a004246277b14b67f9cccee08) | `ifeval-es` | 541 prompts | Consolidated implementation in the fork |

B1 and B2 only include prompts for which every instruction is supported. Compare aggregate results only on identical inputs. The [Spanish rule guide](docs/reglas.md) describes all 25 checkers. The [design notes](docs/diseno-c1.md) explain the choice of a separate Spanish scoring loop.

## Reproducibility and limits

- The native scorer runs all strict checks before building fresh checkers for loose scoring. On rows 1122 and 1129, the reference replaces nonalphabetic letters with random letters. Reusing one checker across both passes can change the score.
- The C5 native task, English and French IFEval and the Spanish reference use the caller’s language detection settings. Without a seed, results can vary. B3 and the pinned C4 baseline use a private seed of 0 when none is supplied. The controlled comparison sets identical seeds explicitly.
- The native task uses the same JSON checker as English and French. Both the reference and native scorer can raise `RecursionError` at extreme depths. Only the B3 prototype retains the iterative fallback.
- The detector has no profiles for Galician, Basque or Serbian. The [validation notes](docs/native-validation.md) document the three affected prompts and the behavior of undetectable text.
- Only word count, uppercase-word count and sentence count load spaCy. A missing model is an installation error.

## Sources and attribution

- [BSC-LT/IFEval_es](https://huggingface.co/datasets/BSC-LT/IFEval_es), Barcelona Supercomputing Center, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The saved example preserves the original prompt and adds hand-written responses.
- Zhou et al., [Instruction-Following Evaluation for Large Language Models](https://arxiv.org/abs/2311.07911), 2023. See [Google's original implementation](https://github.com/google-research/google-research/tree/master/instruction_following_eval).
- [EleutherAI multilingual IFEval](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/ifeval/multilingual), pinned via `lm-eval==0.4.13` for the reference comparison. Adapted rules retain source attribution.
- [Hugging Face Lighteval](https://github.com/huggingface/lighteval/tree/b97a6533bec22c4184b88526366fdf5d73d502c9), the base for the custom tasks and the native fork.
