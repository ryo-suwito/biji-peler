#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# On CUDA cloud images, this resolves to a CUDA-enabled PyTorch wheel when
# available. If your provider requires a specific CUDA index URL, install torch
# first with their command, then rerun this script.
python -m pip install -r requirements.txt

python - <<'PY'
import torch
import tiktoken
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("tiktoken ok")
PY
