#!/bin/bash
#SBATCH --job-name=dp800-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=00:15:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source hpc/worker_env.sh
python -m scripts.smoke --architectures --out "smoke_${SLURM_JOB_ID}"
