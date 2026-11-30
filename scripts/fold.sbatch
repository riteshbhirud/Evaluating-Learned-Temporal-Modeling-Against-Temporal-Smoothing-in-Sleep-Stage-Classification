#!/bin/bash
#SBATCH --job-name=sleep_fold
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2080_ti:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; hostname; date
set +u; module load python/3.11.7 >/dev/null 2>&1; set -u; module list 2>&1 | tail -3
source .venv/bin/activate; which python; python --version
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"; nvidia-smi --query-gpu=name,driver_version --format=csv
python src/train_fold.py --fold "${SLURM_ARRAY_TASK_ID:-0}" $@
date
