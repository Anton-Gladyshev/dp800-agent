# Site-specific setup. Use absolute paths and initialize your site's module system here if needed.
# Example alternatives: source /path/to/venv/bin/activate
# Or: source /path/to/conda/etc/profile.d/conda.sh && conda activate dp800
export PATH="${PATH:-/usr/local/bin:/usr/bin:/bin}"
export DP800_REQUIRE_CUDA=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/dp800-mpl-${SLURM_JOB_ID:-$$}"
python -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda); assert torch.cuda.is_available(), "Request a CUDA GPU and check the PyTorch build"; print(torch.cuda.get_device_name(0))'
