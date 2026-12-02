#!/usr/bin/env bash
#SBATCH --job-name=inference-setup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=results/stage-0/%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
PYTHON=.venv/bin/python
date -u
hostname
scontrol show job "$SLURM_JOB_ID"
git rev-parse HEAD
git status --short
nvidia-smi
"$PYTHON" -u scripts/setup.py
echo "CPU smoke exit status 0"
"$PYTHON" -u - <<'PY'
import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from packaging.requirements import Requirement

print("Python", platform.python_version(), "torch", torch.__version__, "CUDA runtime", torch.version.cuda)
for line in Path("requirements.txt").read_text().splitlines():
    requirement = Requirement(line)
    installed = version(requirement.name)
    print(requirement.name, installed)
    assert installed in requirement.specifier

print("CUDA available", torch.cuda.is_available(), "visible count", torch.cuda.device_count())
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), "free/total bytes", torch.cuda.mem_get_info())
torch.manual_seed(42)
with torch.inference_mode():
    layer = torch.nn.Linear(32, 16, device="cuda", dtype=torch.bfloat16)
    out = layer(torch.ones(4, 32, device="cuda", dtype=torch.bfloat16))
    torch.cuda.synchronize()
    assert out.is_cuda and out.dtype == torch.bfloat16 and torch.isfinite(out).all().item()
    print("BF16 forward passed", tuple(out.shape), out.device, out.dtype, "seed", 42)

revisions = {
    "gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
}
for repo, revision in revisions.items():
    path = Path(hf_hub_download(repo, "config.json", revision=revision, local_files_only=True)).parent
    index = path / "model.safetensors.index.json"
    names = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    weights = [path / name for name in names]
    for file in [path / "config.json", path / "tokenizer.json", *weights]:
        with file.open("rb") as handle:
            assert handle.read(1)
    print(repo, path, len(weights), "weight files readable")
PY
