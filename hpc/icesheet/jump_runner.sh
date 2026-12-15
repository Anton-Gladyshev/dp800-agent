#!/bin/bash
# Runner for a controller that reaches the GPU cluster through a jump host, e.g. a Windows workstation
# -> HU login node -> icesheet. Same steps as hpc/slurm_runner.sh. Accepts Windows-style request paths.
#   export DP800_JUMP=hpc                                  # SSH alias of the jump host (optional)
#   export DP800_HOST=user@sem-icesheet.example.org        # worker login host, as seen from the jump host
#   export DP800_REMOTE=/testpool/ops/user/dp800_agent     # worker project root
set -euo pipefail
: "${DP800_HOST:?Set DP800_HOST}"
: "${DP800_REMOTE:?Set DP800_REMOTE}"
req=${1//\\//}
if ! [[ "$req" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/request\.json$ ]]; then
    echo "Expected a relative RUNS/ARM/TAG/request.json path, got $req" >&2; exit 2
fi
if ! [[ "$DP800_HOST" =~ ^[A-Za-z0-9_][@A-Za-z0-9_.-]*$ && "$DP800_REMOTE" =~ ^/[A-Za-z0-9_./-]+$ ]]; then
    echo "Use a simple SSH host and an absolute project path without spaces." >&2; exit 2
fi
remote() {
    local inner="ssh -o BatchMode=yes -o ServerAliveInterval=60 $DP800_HOST \"cd $DP800_REMOTE && $1\""
    if [[ -n "${DP800_JUMP:-}" ]]; then
        ssh -o ServerAliveInterval=60 "$DP800_JUMP" "$inner"
    else
        ssh -o ServerAliveInterval=60 "$DP800_HOST" "cd $DP800_REMOTE && $1"
    fi
}
dir=$(dirname "$req")
remote "bash hpc/receive.sh '$req'" <"$req"
# sbatch --wait keeps this connection open for the whole trial.
remote "bash hpc/submit_once.sh '$req'" </dev/null
tmp=$(mktemp "$dir/.return.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
remote "cat '$dir/summary.json'" </dev/null >"$tmp"
grep -Eq '"status": "(ok|failed)"' "$tmp" || { echo "No valid summary returned" >&2; exit 1; }
mv "$tmp" "$dir/summary.json"
trap - EXIT
