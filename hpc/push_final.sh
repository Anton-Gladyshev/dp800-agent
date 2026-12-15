#!/bin/bash
# One-way handover to a separate worker tree. This never submits a job.
set -euo pipefail
source hpc/remote_env.sh
runs=${1:-runs}
[[ "$runs" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ && ! -L "$runs" ]] || exit 2
[[ ! -e "$runs/handed_off" ]] || { echo "Controller has already handed off this run." >&2; exit 1; }
[[ -s "$runs/ledger.jsonl" && ! -L "$runs/ledger.jsonl" ]] || { echo "Missing controller ledger." >&2; exit 2; }
shopt -s nullglob
for pending in "$runs"/*/pending.json; do
    echo "Finish pending experiment $pending first." >&2
    exit 1
done
# Transfer only controller decisions and the ledger. Job data, images and weights stay on the cluster.
files=("$runs/ledger.jsonl")
for state in "$runs"/*/state.json; do
    [[ "$state" =~ ^[^/]+/[A-Za-z0-9][A-Za-z0-9_.-]*/state\.json$ && -s "$state" && ! -L "$state" ]] || exit 2
    files+=("$state")
done
COPYFILE_DISABLE=1 tar -cf - "${files[@]}" | dp800_remote bash hpc/receive_final.sh "$runs"
touch "$runs/handed_off"
echo "The HPC now holds the final ledger. Run final evaluation and reporting there."
