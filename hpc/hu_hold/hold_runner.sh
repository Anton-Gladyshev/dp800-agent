#!/bin/bash
# Trial runner for a controller on the HU HPC login node. GPU preference:
#   1. a free GPU inside one of our running "hold-*" Slurm jobs (srun --overlap),
#   2. an L40S that can be allocated right now (srun -p gpu_l40 --immediate),
#   3. the icesheet worker (hpc/slurm_runner.sh over SSH).
# Usage: hold_runner.sh RUNS/ARM/TAG/request.json   (from the controller project root)
set -euo pipefail
req=${1//\\//}
if ! [[ "$req" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*/request\.json$ ]]; then
    echo "Expected a relative RUNS/ARM/TAG/request.json path." >&2; exit 2
fi
W=${DP800_HOLD_WORKER:-/mnt/lustre/scratch/physik/zhaomenx/dp800_worker}
PY=${DP800_HOLD_PYTHON:-/mnt/lustre/scratch/physik/zhaomenx/envs/dp800gpu/bin/python}
L40_PARTITION=${DP800_L40_PARTITION:-gpu_l40}
# The first DP800_HOLD_RESERVED held GPUs only take trials from the runs folder DP800_HOLD_PRIORITY.
PRIORITY=${DP800_HOLD_PRIORITY:-}
RESERVED=${DP800_HOLD_RESERVED:-0}
dir=$(dirname "$req")
log() { echo "[hold_runner $(date +%H:%M:%S)] $*" >&2; }
icesheet() { log "$1 -> icesheet"; exec bash hpc/slurm_runner.sh "$req"; }
[[ -x "$PY" && -f "$W/data/split.json" && -z "${DP800_HOLD_DISABLE:-}" ]] || icesheet "HPC worker not ready"

# Inner command for a job step: one visible GPU, worker env as in hpc/site_env.sh, native env
# (apptainer cannot resolve users inside steps on hpc-cms01-036).
inner() {
    local gpu=$1 R=$W/data/external
    echo "cd $W && export ${gpu:+CUDA_VISIBLE_DEVICES=$gpu} DP800_REQUIRE_CUDA=1 HF_HUB_OFFLINE=1 \
DP800_RESOURCE_DIR=$R DP800_MICRONET_DIR=$R/microscopynet DP800_IMAGENET_DIR=$R/imagenet \
HF_HOME=$R/hf_cache TORCH_HOME=$R/torch_cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/dp800-mpl-\$\$ PYTHONPATH=$W && \
echo host \$(hostname) gpu \$CUDA_VISIBLE_DEVICES && $PY -m scripts.worker $req"
}

stage() {
    # Downloads and derived masks are made on icesheet: mirror them, then copy the request.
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
                    --output="$W/$dir/step-held-$j-$i.out" bash -c "$(inner "$i")" || true
                exec {fd}>&-
                return 0
            fi
            exec {fd}>&-
        done
    done < <(squeue -h -u "$USER" -t R -o "%i %j %b" | awk '$2 ~ /^hold-/ {
        g = $3; sub(/^gres\//, "", g); n = split(g, a, ":"); c = a[n] + 0; if (c < 1) c = 1; print $1, g, c}' | sort -n)
    return 1
}

run_l40() {
    log "no free held GPU, trying $L40_PARTITION"
    stage
    srun -p "$L40_PARTITION" --gres=gpu:l40s:1 -N1 -n1 -c4 --mem=48G --time=04:00:00 \
        --immediate=120 --job-name=dp800-trial --output="$W/$dir/step-l40.out" \
        bash -c "$(inner "")" || true
    [[ -s "$W/$dir/summary.json" ]]
}

run_held || run_l40 || icesheet "no HPC GPU free"
[[ -s "$W/$dir/summary.json" ]] || icesheet "no summary from the HPC GPU"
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
