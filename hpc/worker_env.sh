# Site-specific setup belongs in the worker's hpc/.env.worker. See HPC.md.
source hpc/site_env.sh
if [[ "${DP800_RUNTIME:-python}" = apptainer ]]; then
    [[ -f "$DP800_SIF" ]] || { echo "Missing Apptainer image. Run bash hpc/submit.sh build first." >&2; exit 2; }
    source hpc/apptainer/worker_env.sh
elif [[ -n "${DP800_VENV:-}" ]]; then
    source "$DP800_VENV/bin/activate"
fi
export DP800_REQUIRE_CUDA=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/dp800-mpl-${SLURM_JOB_ID:-$$}"
python -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda); assert torch.cuda.is_available(), "Request a CUDA GPU and check the PyTorch build"; print(torch.cuda.get_device_name(0))'
