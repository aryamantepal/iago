#!/usr/bin/env bash
# One-time setup of the training environment on a GPU machine (Unity or a rented box).
# Run from the repository root:  bash scripts/gpu/setup.sh
# On Unity, run it inside a GPU job so the check below can see a GPU, e.g.
#   srun -p gpu-preempt --gpus=1 -c 2 --mem=8G -t 00:30:00 --pty bash scripts/gpu/setup.sh
set -euo pipefail

PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), f"need Python 3.11+, got {sys.version}"' || {
  echo "Python 3.11+ needed. On Unity, find one with: module spider python   (or module load conda/latest)" >&2
  exit 1
}

if command -v uv >/dev/null; then
  uv venv --python "$PY" .venv
  uv pip install -e '.[dev]' torch     # PyPI's Linux torch wheel is the CUDA build
else
  "$PY" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -e '.[dev]' torch
fi

.venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "CUDA build", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, {p.total_memory / 1e9:.0f} GB, bf16 {torch.cuda.is_bf16_supported()}")
PY
.venv/bin/pytest -q tests/test_train.py tests/test_pack.py
