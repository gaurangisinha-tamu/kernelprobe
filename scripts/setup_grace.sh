#!/bin/bash
# One-time environment setup on Grace. Run inside an interactive GPU job, not
# on a login node — building and importing torch on a login node is what gets
# HPRC accounts flagged.
set -euo pipefail

module purge
module load GCCcore/13.2.0 Python/3.11.5    # verify with: module spider Python

python -m venv "$HOME/triton-env"
source "$HOME/triton-env/bin/activate"
pip install --upgrade pip

# The CUDA build of torch bundles a matching triton on Linux, so it usually
# does not need installing separately. cu121 is a safe default; match it to the
# driver reported by nvidia-smi if that fails.
pip install torch --index-url https://download.pytorch.org/whl/cu121
python -c "import triton" 2>/dev/null || pip install triton
pip install pytest

python - <<'PY'
import torch, triton
print("torch", torch.__version__, "| triton", triton.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY
