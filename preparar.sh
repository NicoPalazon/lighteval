#!/usr/bin/env bash
# Instala el prototipo en una carpeta aislada. No escribe en el checkout de Lighteval.
set -euo pipefail
cd "$(dirname "$0")"
repo=${1:-../lighteval}
revision=b97a6533bec22c4184b88526366fdf5d73d502c9
git -C "$repo" cat-file -e "$revision^{commit}"
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.11.15 .venv
fi
source ./cpu.sh
mkdir -p .cache/spacy "$NLTK_DATA"
src=$(mktemp -d .cache/lighteval-src.XXXXXXXX)
git -C "$repo" archive "$revision" | tar -x -C "$src"

# El registro original carga los tres modelos al importar, incluso para español.
for model in ca_core_news_sm es_core_news_sm xx_sent_ud_sm; do
    wheel="${model}-3.8.0-py3-none-any.whl"
    if [[ ! -f .cache/spacy/$wheel ]]; then
        curl --retry 3 -fsSL "https://github.com/explosion/spacy-models/releases/download/${model}-3.8.0/$wheel" \
            -o ".cache/spacy/$wheel.part"
        mv ".cache/spacy/$wheel.part" ".cache/spacy/$wheel"
    fi
done
(cd .cache/spacy && sha256sum -c ../../spacy.sha256)
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
uv pip install -r requirements.lock 'torch==2.10.0+cpu' "./$src" .cache/spacy/*.whl
uv pip check
python - <<'PY'
import nltk
import torch
assert torch.version.cuda is None
for name in ("punkt", "punkt_tab"):
    nltk.download(name, raise_on_error=True)
PY
