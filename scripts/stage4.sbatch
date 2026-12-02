#!/bin/bash
#SBATCH --job-name=qwen-benchmark
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:40:00
#SBATCH --output=results/stage-4/%j.log
set -eu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export VLLM_NO_USAGE_STATS=1
hostname
nvidia-smi
.venv/bin/python -u -m scripts.benchmark "results/stage-4/$SLURM_JOB_ID" --vllm-python "${1:?pass the vLLM Python executable}"
