#!/bin/bash
# One-time environment setup on TAMU Grace.
#
# The virtual environment goes in $SCRATCH, not $HOME: home is capped at 10 GB
# and 10,000 files, and a PyTorch install exceeds both. $SCRATCH allows 1 TB and
# 250,000 files. Note that $SCRATCH is not backed up, so keep the repository in
# version control rather than relying on the cluster copy.
#
# Safe to run on a login node: this only downloads and installs. Do not run
# anything that touches a GPU there — grace4 and grace5 have none, and heavy
# login-node use violates HPRC fair-use policy.
set -euo pipefail

VENV="$SCRATCH/triton-env"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Verify these against the cluster before trusting them:  mla Python
# PyTorch ships its own CUDA libraries, so no CUDA module is needed.
MODULES="GCCcore/13.2.0 Python/3.11.5"

module purge
# shellcheck disable=SC2086
module load $MODULES
module save triton 2>/dev/null || true   # restore later with: module restore triton

python -m venv "$VENV"
source "$VENV/bin/activate"
pip install -U pip

# The Linux CUDA build of torch bundles a matching Triton, so it rarely needs
# installing separately.
pip install torch
python -c "import triton" 2>/dev/null || pip install triton
pip install pytest
pip install -e "$REPO"     # the harness itself, so `kernelprobe` is on PATH

python - <<'PY'
import torch
print("torch", torch.__version__)
try:
    import triton
    print("triton", triton.__version__)
except ImportError:
    print("triton MISSING")
print("cuda available:", torch.cuda.is_available(), "(False on a login node is expected)")
PY

echo
echo "environment ready at $VENV"
echo "next: srun --partition=gpu --gres=gpu:1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=02:00:00 --pty bash"
showquota || true
