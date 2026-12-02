#!/bin/bash
#SBATCH --job-name=qwen-contiguous
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=results/stage-1/%j.log
set -eu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
hostname
git rev-parse HEAD
nvidia-smi
run=results/stage-1/$SLURM_JOB_ID
mkdir -p "$run"
for size in "${@:-1.7B}"; do
    .venv/bin/python -u -m scripts.stage1 "$size" "$run"
done
