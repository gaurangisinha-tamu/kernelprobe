#!/bin/bash
#SBATCH --job-name=rmsnorm
#SBATCH --output=logs/rmsnorm_%j.out
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
##SBATCH --partition=gpu          # confirm the name with: sinfo -s
##SBATCH --account=<your-account> # TAMU bills jobs to a project allocation

# Submit with:  sbatch scripts/grace_job.sh
# Watch with:   squeue -u $USER

set -euo pipefail
mkdir -p logs

module purge
module load GCCcore/13.2.0 Python/3.11.5    # verify with: module spider Python

source "$HOME/triton-env/bin/activate"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/run_rmsnorm.py
