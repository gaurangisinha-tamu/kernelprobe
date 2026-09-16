#!/bin/bash
##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=rmsnorm
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --output=logs/rmsnorm.%j
##SBATCH --account=<project>    # omit to bill the default account; see: myproject

# Submit:   sbatch scripts/grace_job.sh
# Monitor:  squeue --me
# Cancel:   scancel <jobid>

set -euo pipefail
mkdir -p logs

module purge
module load GCCcore/13.2.0 Python/3.11.5    # or: module restore triton
source "$SCRATCH/triton-env/bin/activate"

nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
python scripts/run_rmsnorm.py
