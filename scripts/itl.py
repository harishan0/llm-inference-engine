"""Paired open-loop ITL experiment using Stage 4 transport and controls."""
import asyncio
import os
import sys
import subprocess
from pathlib import Path

import torch
from transformers import AutoTokenizer
from scripts.benchmark import REVISION, configure, policy, run, save, server, workloads


async def main(mode):
    job = os.environ["SLURM_JOB_ID"]
    base = Path("results/itl") / job
    base.mkdir()
    settings = dict(engine="custom", model="Qwen/Qwen3-4B", revision=REVISION,
                    gpu=torch.cuda.get_device_name(), job=job, seed=42, blocks=640,
                    block_size=16, context_limit=1280, active_cap=8, cache_bytes=0,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    print(settings)
    tok = AutoTokenizer.from_pretrained(settings["model"], revision=REVISION, local_files_only=True)
    count = {"smoke": 4, "final": 64, "soak": 240}.get(mode, 24)
    async with server(settings, base, "custom", sys.executable) as sock:
        for seed in ([51, 52, 53] if mode == "final" else [54] if mode == "soak" else [42]):
            traces, offsets = workloads(tok, dict(seed=seed, short_prompt_tokens=[64, 192],
                                      long_prompt_tokens=[512, 1024], output_tokens=[12, 24]), count)
            warm = [dict(r, budget=3) for r in traces["mixed"][:2]]
            for rate in ([8] if mode in ("smoke", "sweep", "soak") else [5, 8]):
                trace = [dict(r, offset_ns=round(t * 1e9 / rate))
                         for r, t in zip(traces["mixed"], offsets)]
                save(base / f"{seed}-{rate}.json", trace)
                variants = ["fixed", "paged"] if mode == "soak" else ["fixed", "paged", "contiguous"]
                if mode == "sweep":
                    variants = ["four", "wait", "fixed", "paged", "profile"]
                if (seed + rate) % 2:
                    variants.reverse()
                if mode == "round":
                    variants = ["before", "after", "repeat", "control"]
                for label in variants:
                    fixed = label in ("fixed", "wait", "four")
                    config = dict(policy(None, "contiguous" if fixed or label == "contiguous" else "paged", fixed),
                                  graph=mode in ("final", "soak") or label in ("after", "repeat"),
                                  trim_cache=True, cap=4 if label == "four" else 8, wait_ms=10 if label == "wait" else 0)
                    name = f"{seed}-{rate}-{label}"
                    profile = label == "profile"
                    status = await configure(sock, config, warm, name, profile)
                    info = dict(settings, **config, trace_seed=seed, rate=rate)
                    info.update(status)
                    metrics = await run(sock, base, name, trace, info, profile=profile)
                    assert metrics["completed"] == count and not metrics["multi_token_chunks"]


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
