#!/bin/bash
#SBATCH --job-name=qwen-scheduling
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=results/stage-3/%j.log
set -eu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
hostname
git rev-parse HEAD
nvidia-smi
.venv/bin/python -u -m scripts.stage3 "results/stage-3/$SLURM_JOB_ID" "$@"
