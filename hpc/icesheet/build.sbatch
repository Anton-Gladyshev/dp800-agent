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
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source hpc/site_env.sh
out=${DP800_SIF:-/testpool/ops/${USER:-$(id -un)}/Container/dp800/dp800-cu118.sif}
mkdir -p "$(dirname "$out")"
APPTAINER_TMPDIR=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/dp800build.XXXXXXXX")
export APPTAINER_TMPDIR
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$(dirname "$out")/cache}
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT
mkdir -p "$APPTAINER_CACHEDIR"
apptainer build --fakeroot "$out" "${SLURM_SUBMIT_DIR:-$PWD}/hpc/icesheet/dp800-cu118.def"
