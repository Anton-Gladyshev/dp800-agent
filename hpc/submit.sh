#!/bin/bash
# Keep scheduler settings on the submission host. Do not send the login environment to jobs.
set -euo pipefail
source hpc/profile.sh cluster
kind=${1:-}
shift || true
args=(--export=NIL)
case "$kind" in
    train)
        [[ $# == 1 ]] || { echo "A training request is required." >&2; exit 2; }
        job=hpc/train.sbatch
        args=(--wait --export=NIL --output="$(dirname "$1")/slurm-%j.out")
        ;;
    build) job=hpc/apptainer/build.sbatch ;;
    final|panels|smoke) job=hpc/$kind.sbatch ;;
    *) echo "Usage: bash hpc/submit.sh {train|build|final|panels|smoke} [arguments]" >&2; exit 2 ;;
esac
[[ -z "${DP800_SLURM_PARTITION:-}" ]] || args+=("--partition=$DP800_SLURM_PARTITION")
[[ -z "${DP800_SLURM_ACCOUNT:-}" ]] || args+=("--account=$DP800_SLURM_ACCOUNT")
if [[ "$kind" != build ]]; then
    [[ -z "${DP800_SLURM_GRES:-}" ]] || args+=("--gres=$DP800_SLURM_GRES")
    [[ -z "${DP800_SLURM_CPUS:-}" ]] || args+=("--cpus-per-task=$DP800_SLURM_CPUS")
    [[ -z "${DP800_SLURM_MEM:-}" ]] || args+=("--mem=$DP800_SLURM_MEM")
    [[ -z "${DP800_SLURM_TIME:-}" ]] || args+=("--time=$DP800_SLURM_TIME")
fi
exec sbatch "${args[@]}" "$job" "$@"
