#!/bin/bash
#SBATCH --job-name=dp800-final
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
# Example invocation from project root: sbatch --export=NIL hpc/final.sbatch runs B0 B1 B2 B3 B2-noLit
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source hpc/worker_env.sh
runs=$1
shift
if [[ "$#" -eq 0 ]]; then echo "Specify completed arms." >&2; exit 2; fi
python -m scripts.final_eval --runs "$runs" --arms "$@"
python -m scripts.report --runs "$runs" --out "$runs/report"
