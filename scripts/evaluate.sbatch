#!/bin/bash
#SBATCH --job-name=sleep_eval
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; hostname; date
set +u; module load python/3.11.7 >/dev/null 2>&1; set -u
source .venv/bin/activate; which python; export OMP_NUM_THREADS=1
P="$1"
python src/evaluate.py --run "outputs/runs/$P" --out "results/$P" --workers 8
python src/figures.py --res "results/$P"
date
