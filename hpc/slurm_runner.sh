#!/bin/bash
# Called by --runner. No DP800_HOST means a shared-filesystem submission.
set -euo pipefail
req=$1
if ! [[ "$req" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/request\.json$ ]]; then
    echo "Expected a relative RUNS/ARM/TAG/request.json path under the project root." >&2
    exit 2
fi
if [[ -z "${DP800_HOST:-}" ]]; then
    if [[ -n "${DP800_REMOTE:-}" ]]; then echo "Missing DP800_HOST" >&2; exit 2; fi
    exec bash hpc/submit_once.sh "$req"
fi
source hpc/remote_env.sh
dir=$(dirname "$req")
# Only transfer training parameters and the split signature. No local shell environment.
ssh "$DP800_HOST" "cd '$DP800_REMOTE' && bash hpc/receive.sh '$req'" <"$req"
ssh -n "$DP800_HOST" "cd '$DP800_REMOTE' && bash hpc/submit_once.sh '$req'"
tmp=$(mktemp "$dir/.return.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
ssh -n "$DP800_HOST" "cd '$DP800_REMOTE' && cat '$dir/summary.json'" >"$tmp"
python -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"] in ("ok","failed")' "$tmp"
mv "$tmp" "$dir/summary.json"
