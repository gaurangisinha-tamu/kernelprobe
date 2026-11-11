#!/bin/bash
##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=kernelprobe
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=gpu
#SBATCH --output=logs/kernelprobe.%j
##SBATCH --account=<project>    # omit to bill the default account; see: myproject

# Submit:   sbatch scripts/grace_job.sh
# Monitor:  squeue --me
# Cancel:   scancel <jobid>
#
# Runs every stage even if an earlier one fails, so one log shows the whole
# picture: is the harness sound on this GPU, and is the kernel correct and fast.

set -uo pipefail
mkdir -p logs

module purge
module load GCCcore/13.2.0 Python/3.11.5    # or: module restore triton
source "$SCRATCH/triton-env/bin/activate"

status=0
stage() { echo; echo "=================== $1"; }

stage "device"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch, triton; print('torch', torch.__version__, '| triton', triton.__version__)"

stage "harness self-validation (PyTorch and Triton fixtures)"
kernelprobe selftest || status=1

stage "test suite"
pytest -q || status=1

stage "rmsnorm: correctness and performance"
python scripts/run_rmsnorm.py || status=1

stage "done (exit $status)"
exit $status
