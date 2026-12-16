#!/bin/bash
# Trial runner for a controller on a Slurm login node. GPU preference:
#   1. a free GPU inside one of our running "hold-*" Slurm jobs (srun --overlap),
#   2. an immediately available GPU on the optional overflow partition,
#   3. the fallback worker (hpc/slurm_runner.sh over SSH).
# Usage: hold_runner.sh RUNS/ARM/TAG/request.json   (from the controller project root)
set -euo pipefail
req=${1//\\//}
if ! [[ "$req" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/request\.json$ ]]; then
    echo "Expected a relative RUNS/ARM/TAG/request.json path." >&2; exit 2
fi
source hpc/profile.sh controller
W=${DP800_HOLD_WORKER:-}
PY=${DP800_HOLD_PYTHON:-}
PARTITION=${DP800_L40_PARTITION:-}
# The first DP800_HOLD_RESERVED held GPUs only take trials from the runs folder DP800_HOLD_PRIORITY.
PRIORITY=${DP800_HOLD_PRIORITY:-}
RESERVED=${DP800_HOLD_RESERVED:-0}
dir=$(dirname "$req")
log() { echo "[hold_runner $(date +%H:%M:%S)] $*" >&2; }
fallback() { log "$1 -> fallback"; exec bash hpc/slurm_runner.sh "$req"; }
[[ -n "$W" && -x "$PY" && -f "$W/data/split.json" && -z "${DP800_HOLD_DISABLE:-}" ]] || fallback "Local hold worker not configured or unavailable"
: "${DP800_HOST:?Set the fallback SSH host}" "${DP800_REMOTE:?Set the fallback project directory}"
# Pass private paths as positional arguments. Expand them only on the allocated node.
step=(
    bash -c '
        set -euo pipefail
        cd "$1"
        R=$PWD/data/external
        if [[ -n "$4" ]]; then export CUDA_VISIBLE_DEVICES=$4; fi
        export DP800_REQUIRE_CUDA=1 HF_HUB_OFFLINE=1 DP800_RESOURCE_DIR=$R
        export DP800_MICRONET_DIR=$R/microscopynet DP800_IMAGENET_DIR=$R/imagenet
        export HF_HOME=$R/hf_cache TORCH_HOME=$R/torch_cache
        export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        export MPLCONFIGDIR=/tmp/dp800-mpl-$$ PYTHONPATH=$PWD
        exec "$2" -m scripts.worker "$3"
    ' -- "$W" "$PY" "$req"
)

stage() {
    # Downloads and derived masks are made on the fallback worker: mirror them, then copy the request.
    rsync -a "$DP800_HOST:$DP800_REMOTE/data/external/" "$W/data/external/" 2>/dev/null \
        || log "external data mirror failed, using the last copy"
    mkdir -p "$W/$dir"
    cp "$req" "$W/$req"
    rm -f "$W/$dir/summary.json"
}

run_held() {
    mkdir -p "$W/.slots"
    local j g n i fd k=0
    while read -r j g n; do
        for ((i = 0; i < n; i++, k++)); do
            if ((k < RESERVED)) && [[ -n "$PRIORITY" && "${req%%/*}" != $PRIORITY ]]; then continue; fi
            exec {fd}>"$W/.slots/${j}_${i}.lock"
            if flock -n "$fd"; then
                log "$req on held job $j GPU $i"
                stage
                srun --jobid="$j" --overlap -N1 -n1 -c8 --mem=48G --gres="$g" \
                    --output="$W/$dir/step-held-$j-$i.out" "${step[@]}" "$i" || true
                exec {fd}>&-
                return 0
            fi
            exec {fd}>&-
        done
    done < <(squeue -h -u "$USER" -t R -o "%i %j %b" | awk '$2 ~ /^hold-/ {
        g = $3; sub(/^gres\//, "", g); n = split(g, a, ":"); c = a[n] + 0; if (c < 1) c = 1; print $1, g, c}' | sort -n)
    return 1
}

run_immediate() {
    log "no free held GPU, trying an immediate allocation"
    local -a options=()
    if [[ -n "$PARTITION" ]]; then options+=(-p "$PARTITION"); fi
    stage
    srun "${options[@]}" --gres="${DP800_HOLD_GRES:-gpu:1}" -N1 -n1 -c4 --mem=48G --time=04:00:00 \
        --immediate=120 --job-name=dp800-trial --output="$W/$dir/step-l40.out" \
        "${step[@]}" "" || true
    [[ -s "$W/$dir/summary.json" ]]
}

run_held || run_immediate || fallback "no HPC GPU free"
[[ -s "$W/$dir/summary.json" ]] || fallback "no summary from the HPC GPU"
tmp=$(mktemp "$dir/.return.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cp "$W/$dir/summary.json" "$tmp"
python - "$req" "$tmp" <<'PY'
import json, sys
from pathlib import Path
request, result = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
if result.get("status") not in ("ok", "failed") or any(
        result.get(k) != request[k] for k in ("arm", "tag", "fingerprint", "data_signature")):
    raise SystemExit("Worker reply does not match the trial request.")
PY
mv "$tmp" "$dir/summary.json"
trap - EXIT
