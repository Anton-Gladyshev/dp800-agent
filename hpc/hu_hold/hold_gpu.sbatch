#!/bin/bash
# Hold GPUs for the dp800 controller (hold_runner.sh runs trials inside with srun --overlap).
# Submit e.g.: sbatch -p gpu_h100 --gres=gpu:h100nvl:1 --time=23:00:00 hpc/hu_hold/hold_gpu.sbatch
#SBATCH --job-name=hold-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/mnt/lustre/scratch/physik/zhaomenx/gpu_hold/hold_%j.out
echo "host $(hostname) job $SLURM_JOB_ID gpus $CUDA_VISIBLE_DEVICES start $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
sleep infinity
