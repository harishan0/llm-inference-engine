"""Open-loop capacity trials on the Stage 4 Unix socket."""
import asyncio
import math
import os
import platform
import random
import sys
from pathlib import Path

import torch
import transformers
from scripts.benchmark import REVISION, configure, policy, run, save, server
from scripts.capacity_report import analyze


MIX = [(256, 64)] * 10 + [(1024, 128)] * 7 + [(2048, 256)] * 3
HELD = (81, 82, 83)


def workload(tok, seed, n, rate, lead):
    rng = random.Random(seed)
    body = tok.encode(" Inventory entries were counted, sorted and checked for discrepancies.", add_special_tokens=False)
    end = tok.encode(" Give a numbered list of observations and explain each one.\nAnswer:", add_special_tokens=False)
    rows = []
    for i in range(-lead, n):
        if i < 0:
            length, budget = MIX[i % 20]
        else:
            if i % 20 == 0:
                deck = MIX.copy()
                rng.shuffle(deck)
            length, budget = deck[i % 20]
        prefix = tok.encode(f"Report {seed} item {i}: ", add_special_tokens=False)
        ids = (prefix + body * 256)[:length-len(end)] + end
        assert len(ids) == length
        rows.append(dict(key=str(i), kind="short" if length == 256 else "long",
                         budget=budget, token_ids=ids, offset_ns=round((i+lead)*1e9/rate)))
    return rows


def configuration(label):
    """Choose a scheduler, graph policy and optional pool size from a trial label."""
    variant, _, size = label.partition("_")
    fixed = variant.startswith("f")
    contiguous = fixed or variant.startswith("c")
    return dict(
        policy(None, "contiguous" if contiguous else "paged", fixed),
        pool_blocks=int(size) if size else 1152,
        prefill_graphs=[256, 1024, 2048] if variant.rstrip("w").endswith("g") else [],
        graph=variant != "eager",
        trim_cache=True,
        cap=4 if variant.startswith("f4") else 8,
        wait_ms=50 if variant.endswith("w") else 0,
    )


async def main(mode, *specs):
    job = os.environ["SLURM_JOB_ID"]
    base = Path("results/capacity") / job
    base.mkdir()
    settings = dict(engine="custom", model="Qwen/Qwen3-4B", revision=REVISION,
                    gpu=torch.cuda.get_device_name(), job=job, seed=70, blocks=1152,
                    block_size=16, context_limit=2304, active_cap=8, cache_bytes=0,
                    python=platform.python_version(), cuda=torch.version.cuda, torch=torch.__version__,
                    transformers=transformers.__version__, timeout_s=1500, budget_gib=16,
                    allocator_gib=14, held=HELD, mix=MIX, mode=mode, specs=specs)
    print(settings)
    save(base / "settings.json", settings)
    tok = transformers.AutoTokenizer.from_pretrained(settings["model"], revision=REVISION, local_files_only=True)
    async with server(settings, base, "custom", sys.executable) as sock:
        for spec in specs:
            seed, rate, labels = spec.split(":")
            seed, rate = int(seed), float(rate)
            assert (seed in HELD) == (mode == "final")
            n = 20 * math.ceil(300 * rate / 20) if mode == "final" else 20
            if mode in ("round", "pressure"):
                n = 60
            lead = math.ceil(12 * rate) if mode in ("final", "round", "pressure") else 0
            trace = workload(tok, seed, n, rate, lead)
            if mode == "smoke":
                trace = [next(r for r in trace if r["budget"] == b) for b in (64,128,256)]
                trace = [dict(r, key=str(i), offset_ns=round(i*1e9/rate)) for i,r in enumerate(trace)]
                n = len(trace)
            save(base / f"{seed}-{rate}.json", trace)
            for label in labels.split(","):
                cfg = configuration(label)
                name = f"{seed}-{rate}-{label}"
                warm = [dict(r, offset_ns=0, budget=4) for r in trace[:3]]
                status = await configure(sock, cfg, warm, name)
                info = dict(settings, **cfg, trace_seed=seed, rate=rate, lead=lead, count=n, label=label)
                info.update(status)
                await run(sock, base, name, trace, info)
                analyze(base / name)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
