#!/bin/bash
# On the worker login node, independently of Slurm and the training container.
set -euo pipefail
umask 077
dir=$(dirname "$1")
mkdir -p "$dir"
# A resumed iteration can discover different sources. Keep its transfer private and
# temporary, separate from immutable training requests and the final ledger.
request=$(mktemp "$dir/.fetch.XXXXXXXX")
trap 'rm -f -- "$request"' EXIT
cat >"$request"
out=$(mktemp "$dir/.fetchout.XXXXXXXX")
trap 'rm -f -- "$request" "$out" "$out.json"' EXIT
python3 -m scripts.find_data --download "$3" --max-gb "$2" --sources "$request" --out "$dir" --json-log >"$out"
grep -v '^\[' "$out" || true
grep '^\[' "$out" | tail -n 1 >"$out.json"
# Describe datasets with image tools from the training container (polygon/colour masks, label values).
[[ -f hpc/site_env.sh ]] && source hpc/site_env.sh
: "${DP800_SIF:=/testpool/ops/${USER:-$(id -un)}/Container/dp800/dp800-cu118.sif}"
if [[ -s "$out.json" && -f "$DP800_SIF" ]] && command -v apptainer >/dev/null &&
   described=$(apptainer exec -B "${DP800_BIND:-/testpool}" --pwd "$PWD" "$DP800_SIF" env PYTHONPATH="$PWD" \
       python -m scripts.prepare_external --log "$out.json" 2>/dev/null | grep '^\[' | tail -n 1) && [[ -n "$described" ]]; then
    printf '%s\n' "$described"
else
    cat "$out.json"
fi
