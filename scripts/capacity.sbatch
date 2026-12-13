#!/bin/bash
#SBATCH --job-name=qwen-capacity
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#SBATCH --output=results/capacity/%j.log
set -eu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
hostname
git rev-parse HEAD
export CAPACITY_ALLOC_GIB=14
sha256sum engine/*.py scripts/{capacity,capacity_report,capacity_check,benchmark,benchmark_client,benchmark_server}.py
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,power.limit --format=csv
if [[ $1 == check ]]; then
    exec .venv/bin/python -u -m scripts.capacity_check "$2"
fi
.venv/bin/python -u -m scripts.capacity "$@"
