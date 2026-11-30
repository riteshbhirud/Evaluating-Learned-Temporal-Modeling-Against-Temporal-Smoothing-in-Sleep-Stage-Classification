#!/bin/bash
#SBATCH --job-name=sleep_supp
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; hostname; date
set +u; module load python/3.11.7 >/dev/null 2>&1; set -u
source .venv/bin/activate; which python; export OMP_NUM_THREADS=2
python src/supplement.py
