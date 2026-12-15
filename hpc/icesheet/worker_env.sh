# Copy over hpc/worker_env.sh in the worker tree. Called from the project root.
source hpc/site_env.sh
: "${DP800_SIF:=/testpool/ops/${USER:-$(id -un)}/Container/dp800/dp800-cu118.sif}"
: "${DP800_BIND:=/testpool}"
python() { apptainer exec --nv -B "$DP800_BIND" "$DP800_SIF" python "$@"; }
export DP800_REQUIRE_CUDA=1
export APPTAINERENV_DP800_REQUIRE_CUDA=1 APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_DP800_RESOURCE_DIR="$DP800_RESOURCE_DIR"
export APPTAINERENV_DP800_MICRONET_DIR="$DP800_MICRONET_DIR"
export APPTAINERENV_DP800_IMAGENET_DIR="$DP800_IMAGENET_DIR"
export APPTAINERENV_HF_HOME="$HF_HOME" APPTAINERENV_TORCH_HOME="$TORCH_HOME"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/dp800-mpl-${SLURM_JOB_ID:-$$}"
python -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda); assert torch.cuda.is_available(), "Request a CUDA GPU and check the PyTorch build"; print(torch.cuda.get_device_name(0))'
