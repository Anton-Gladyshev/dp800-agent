# Worker setup for an Apptainer site (tested on icesheet V100 nodes). Copy over hpc/worker_env.sh on the worker.
# Every python call runs inside the container built from dp800-cu118.def.
export PATH=/usr/local/bin:/usr/bin:/bin
: "${DP800_SIF:=/testpool/ops/$USER/Container/dp800/dp800-cu118.sif}"
: "${DP800_BIND:=/testpool}"
python() { apptainer exec --nv -B "$DP800_BIND" "$DP800_SIF" python "$@"; }
export DP800_REQUIRE_CUDA=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/dp800-mpl-${SLURM_JOB_ID:-$$}"
python -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda); assert torch.cuda.is_available(), "Request a CUDA GPU and check the PyTorch build"; print(torch.cuda.get_device_name(0))'
