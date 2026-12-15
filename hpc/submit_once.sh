#!/bin/bash
# Protect against duplicate jobs after disconnection. Controller calls this on the submission host.
set -euo pipefail
umask 077
req=$1
dir=$(dirname "$req")
if [[ -s "$dir/summary.json" ]]; then exit 0; fi
if ! mkdir "$dir/submitted" 2>/dev/null; then
    echo "An earlier job may be queued or running. Check squeue and $dir/submission.log. Resume after it finishes." >&2
    exit 1
fi
sbatch --wait --export=NIL --output="$dir/slurm-%j.out" hpc/train.sbatch "$req" 2>&1 | tee "$dir/submission.log"
test -s "$dir/summary.json"
