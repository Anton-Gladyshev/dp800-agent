#!/bin/bash
# icesheet variant of hpc/train.sbatch. Copy over hpc/train.sbatch on the worker.
# disable-binding lets a job take a free GPU when the CPU cores tied to it are busy.
#SBATCH --job-name=dp800-trial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=cosmic
#SBATCH --gres=gpu:v100:1
#SBATCH --gres-flags=disable-binding
#SBATCH --nice=50
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source hpc/worker_env.sh
python -m scripts.worker "$1"
