#!/bin/bash
# Build the container on a CPU allocation: sbatch hpc/icesheet/build.sbatch
# Fakeroot builds fail on network file systems, so the build directory must be node-local.
#SBATCH --job-name=dp800-build
#SBATCH --partition=cosmic
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
out=${DP800_SIF:-/testpool/ops/${USER:-$(id -un)}/Container/dp800/dp800-cu118.sif}
mkdir -p "$(dirname "$out")"
export APPTAINER_TMPDIR=/tmp/dp800build_$SLURM_JOB_ID
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$(dirname "$out")/cache}
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT
apptainer build --fakeroot "$out" "${SLURM_SUBMIT_DIR:-$PWD}/hpc/icesheet/dp800-cu118.def"
