#!/bin/bash
# Called by --runner. No SSH variables means a shared-filesystem submission.
set -euo pipefail
source hpc/profile.sh controller
if [[ "${DP800_TRANSPORT:-}" == manual ]]; then
    echo "Manual profile selected. Use --stage for file handoff." >&2; exit 2
fi
req=${1//\\//}
if ! [[ "$req" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/request\.json$ ]]; then
    echo "Expected a relative RUNS/ARM/TAG/request.json path under the project root." >&2
    exit 2
fi
if [[ -z "${DP800_HOST:-}${DP800_REMOTE:-}${DP800_JUMP:-}" ]]; then
    exec bash hpc/submit_once.sh "$req"
fi
source hpc/remote_env.sh
dir=$(dirname "$req")
dp800_remote bash hpc/receive.sh "$req" <"$req"
dp800_remote bash hpc/submit_once.sh "$req" </dev/null
tmp=$(mktemp "$dir/.return.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
dp800_remote cat "$dir/summary.json" </dev/null >"$tmp"
# Only install a complete, matching reply. Keep remote login banners out of the ledger.
python - "$req" "$tmp" <<'PY'
import json
import sys
from pathlib import Path
request, result = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
if result.get("status") not in ("ok", "failed") or any(
        result.get(k) != request[k] for k in ("arm", "tag", "fingerprint", "data_signature")):
    raise SystemExit("Worker reply does not match the trial request.")
PY
mv "$tmp" "$dir/summary.json"
trap - EXIT
