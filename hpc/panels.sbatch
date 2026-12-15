#!/bin/bash
#SBATCH --job-name=dp800-val
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source hpc/worker_env.sh
python -m scripts.validation_panels "$@"
