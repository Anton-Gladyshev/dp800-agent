#!/bin/bash
# One-way handover to a separate remote tree. Does not submit a test or overwrite an HPC ledger.
set -euo pipefail
source hpc/remote_env.sh
runs=${1:-runs}
[[ "$runs" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || exit 2
[[ -s "$runs/ledger.jsonl" ]] || { echo "Missing controller ledger." >&2; exit 2; }
shopt -s nullglob
for pending in "$runs"/*/pending.json; do
    echo "Finish pending experiment $pending first." >&2
    exit 1
done
# Transfer only controller decisions and the ledger. Job data, images and weights stay on the cluster.
files=("$runs/ledger.jsonl" "$runs"/*/state.json)
ssh -n "$DP800_HOST" "cd '$DP800_REMOTE' && test -d '$runs' && test ! -e '$runs/ledger.jsonl'" || {
    echo 'Check the remote project path. An existing remote ledger must be kept intact.' >&2
    exit 1
}
COPYFILE_DISABLE=1 tar -cf - "${files[@]}" | ssh "$DP800_HOST" "cd '$DP800_REMOTE' && tar -xkf -"
touch "$runs/handed_off"
echo "The HPC now holds the final ledger. Run final evaluation and reporting there."
