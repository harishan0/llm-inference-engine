#!/bin/bash
#SBATCH --job-name=qwen-benchmark
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --output=results/itl/%j.log
set -eu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
hostname
git rev-parse HEAD
sha256sum scripts/{benchmark,benchmark_server,itl}.py engine/*.py
nvidia-smi
.venv/bin/python -u -m scripts.itl "$@"
.venv/bin/python -m scripts.itl_report "results/itl/$SLURM_JOB_ID"
