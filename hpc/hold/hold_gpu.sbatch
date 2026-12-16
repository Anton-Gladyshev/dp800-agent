#!/bin/bash
# Hold GPUs for the dp800 controller (hold_runner.sh runs trials inside with srun --overlap).
# Example: sbatch --gres=gpu:1 --time=04:00:00 hpc/hold/hold_gpu.sbatch
#SBATCH --job-name=hold-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=hold_%j.out
echo "job $SLURM_JOB_ID gpus $CUDA_VISIBLE_DEVICES start $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
sleep infinity
