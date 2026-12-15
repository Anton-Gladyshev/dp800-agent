#!/bin/bash
#SBATCH --job-name=dp800-trial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
# Add account, partition and GPU type directives for your site above the first executable line.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source hpc/worker_env.sh
python -m scripts.worker "$1"
