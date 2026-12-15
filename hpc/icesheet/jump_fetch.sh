#!/bin/bash
# Fetch runner for the agent's resource step. Compute nodes are often offline, so open-licensed data and
# weights are downloaded on the worker's login node into data/external. Uses the same variables as
# jump_runner.sh. Prints the download log as the last JSON line.
set -euo pipefail
: "${DP800_HOST:?Set DP800_HOST}"
: "${DP800_REMOTE:?Set DP800_REMOTE}"
req=${1//\\//}
[[ "$req" =~ ^[A-Za-z0-9][A-Za-z0-9_./-]*\.json$ ]] || { echo "Expected a relative JSON path, got $req" >&2; exit 2; }
cmd="mkdir -p \$(dirname '$req') && cat > '$req' && python3 -m scripts.find_data --download data/external --sources '$req' --out \$(dirname '$req') --json-log"
if [[ -n "${DP800_JUMP:-}" ]]; then
    ssh -o ServerAliveInterval=60 "$DP800_JUMP" "ssh -o BatchMode=yes $DP800_HOST \"cd $DP800_REMOTE && $cmd\"" <"$req"
else
    ssh -o ServerAliveInterval=60 "$DP800_HOST" "cd $DP800_REMOTE && $cmd" <"$req"
fi
