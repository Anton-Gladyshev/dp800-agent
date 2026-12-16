# Optional worker-local settings. The submitter's shell is isolated with --export=NIL.
# Run from the project root on the cluster. Keep credentials out of this file.
export PATH="${PATH:-/usr/local/bin:/usr/bin:/bin}"
source hpc/profile.sh cluster
if [[ -f hpc/.env.worker ]]; then
    source hpc/.env.worker
fi
: "${DP800_SIF:=$PWD/data/containers/dp800-cu118.sif}"
: "${DP800_BIND:=$PWD}"
: "${DP800_RESOURCE_DIR:=data/external}"
if [[ "$DP800_RESOURCE_DIR" != /* ]]; then DP800_RESOURCE_DIR="$PWD/$DP800_RESOURCE_DIR"; fi
export DP800_RESOURCE_DIR
export DP800_MICRONET_DIR="${DP800_MICRONET_DIR:-$DP800_RESOURCE_DIR/microscopynet}"
export DP800_IMAGENET_DIR="${DP800_IMAGENET_DIR:-$DP800_RESOURCE_DIR/imagenet}"
export HF_HOME="${HF_HOME:-$DP800_RESOURCE_DIR/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$DP800_RESOURCE_DIR/torch_cache}"
export HF_HUB_OFFLINE=1
