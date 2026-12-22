# Desde el directorio del prototipo, ejecutar con "source ./cpu.sh".
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export ACCELERATE_USE_CPU=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HOME="$PWD/.cache/huggingface" NLTK_DATA="$PWD/.cache/nltk_data"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
# La CLI carga la tarea desde un archivo y necesita encontrar sus módulos hermanos.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
source .venv/bin/activate
