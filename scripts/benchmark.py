"""Run the Stage 4 pilot, controlled ablations and vLLM reference on one GPU."""
import argparse
import asyncio
import hashlib
import json
import os
import random
import signal
import socket as network
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic_ns

from scripts.benchmark_client import control, replay, summarize
from scripts.stage3 import REVISION, make_trace


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def policy(chunk_size=None, layout="paged", static_cohorts=False):
    return dict(chunk_size=chunk_size, layout=layout, static_cohorts=static_cohorts)


def workloads(tokenizer, config, count):
    rng = random.Random(config["seed"])
    intervals = [0]
    for _ in range(count - 1):
        intervals.append(intervals[-1] + rng.expovariate(1))
    intervals = [t * (count - 1) / intervals[-1] for t in intervals]
    classes = ["long"] * (count // 4) + ["short"] * (count - count // 4)
    rng.shuffle(classes)
    traces = {"mixed": [], "short": []}
    for i, kind in enumerate(classes):
        short, _, long = make_trace(tokenizer, dict(config, seed=config["seed"] + i))
        traces["mixed"].append(dict(short if kind == "short" else long, key=str(i)))
        traces["short"].append(dict(short, key=str(i)))
    return traces, intervals


async def gpu_memory(samples, stop):
    while not stop.is_set():
        query = await asyncio.create_subprocess_exec(
            "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
        )
        stdout, _ = await query.communicate()
        if query.returncode or len(stdout.splitlines()) != 1:
            raise RuntimeError("Stage 4 requires a node with a single full GPU visible to nvidia-smi")
        samples.append(dict(time_ns=monotonic_ns(), memory_bytes=int(stdout.strip()) * 1024**2))
        try:
            await asyncio.wait_for(stop.wait(), .25)
        except TimeoutError:
            pass


@asynccontextmanager
async def server(settings, base, engine, python, *, log_label=None):
    with tempfile.TemporaryDirectory(prefix="llmbench-") as tmp, (base / f"{log_label or engine}.log").open("w") as log:
        socket = str(Path(tmp) / "stream.sock")
        arguments = {key: settings[key] for key in
                     ("model", "revision", "seed", "blocks", "block_size", "context_limit", "active_cap", "cache_bytes")}
        args = ["--engine", engine, "--socket", socket]
        for key, value in arguments.items():
            args.extend(("--" + key.replace("_", "-"), str(value)))
        environment = dict(os.environ)
        if engine == "vllm":
            # The workload is greedy. Skip JIT compilation of the random sampler at warm-up.
            environment["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        process = await asyncio.create_subprocess_exec(
            python, "-u", "-m", "scripts.benchmark_server", *args,
            stdout=log, stderr=log, start_new_session=True, env=environment,
        )
        try:
            for _ in range(600):
                if Path(socket).exists():
                    break
                if process.returncode is not None:
                    raise RuntimeError(f"{engine} startup exited {process.returncode}; see {log.name}")
                await asyncio.sleep(.5)
            else:
                raise TimeoutError(f"{engine} startup timed out; see {log.name}")
            yield socket
        finally:
            if process.returncode is None:
                process.send_signal(signal.SIGINT)
                try:
                    await asyncio.wait_for(process.wait(), 30)
                except TimeoutError:
                    os.killpg(process.pid, signal.SIGKILL)
                    await process.wait()


def tag_trace(trace, tag):
    return [dict(r, key=f"{tag}/{r['key']}") for r in trace]


async def configure(socket, configuration, warmup, label, profile=False):
    status = await control(socket, "configure", **configuration, profile=False)
    await replay(socket, tag_trace(warmup, f"warm-{label}"))
    if profile:
        await control(socket, "configure", **configuration, profile=True)
    return status


async def run(socket, base, name, trace, settings, repetition=1, profile=False):
    folder = base / name
    folder.mkdir(exist_ok=False)
    await control(socket, "reset")
    samples = []
    stop = asyncio.Event()
    monitor = asyncio.create_task(gpu_memory(samples, stop))
    try:
        data = await asyncio.wait_for(replay(socket, tag_trace(trace, name)), settings.get("timeout_s", 360))
    finally:
        stop.set()
        await monitor
    stats = await control(socket, "stats")
    settings = dict(settings, name=name, repetition=repetition, diagnostic=profile)
    save(folder / "manifest.json", settings)
    save(folder / "client.json", data)
    save(folder / "gpu-memory.json", samples)
    with (folder / "engine.jsonl").open("w") as log:
        for event in stats["events"]:
            log.write(json.dumps(event) + "\n")
    if stats.get("timings_ms"):
        save(folder / "cuda-timings.json", stats["timings_ms"])
    summary = summarize(data)
    iterations = [e for e in stats["events"] if e["event"] == "iteration"]
    blocks = settings.get("blocks")
    summary.update(
        peak_gpu_used_bytes=max(s["memory_bytes"] for s in samples),
        peak_torch_allocated_bytes=stats.get("peak_allocated_bytes"),
        peak_reserved_bytes=stats.get("peak_reserved_bytes"),
        peak_queue_depth=max((e["queue_depth"] for e in iterations), default=0),
        peak_live_kv_slots=max((e.get("live_kv_slots", 0) for e in iterations), default=0)
        if settings["engine"] == "custom" else None,
        peak_vllm_used_kv_slots=round(max((e["kv_usage"] for e in iterations), default=0) * blocks)
        * settings["block_size"] if settings["engine"] == "vllm" and blocks else None,
        fragmentation_waits=sum(e["event"] == "fragmentation_wait" for e in stats["events"]),
        max_submit_lag_ms=max((r["submitted_ns"] - r["scheduled_ns"]) / 1e6 for r in data["requests"]),
    )
    save(folder / "metrics.json", summary)
    print(name, json.dumps(summary), flush=True)
    return summary


async def vllm_reference(base, settings, traces, pick, python):
    warmup = traces["warmup"]
    async with server(settings, base, "vllm", python) as sock:
        status = await configure(sock, policy(), warmup, "vllm")
        for i in range(1, settings["repetitions"] + 1):
            await run(sock, base, f"vllm-medium-{i}", traces["medium"],
                      dict(settings, **dict(status, engine="vllm"), workload="medium", trace="medium",
                           reference_for=pick), i)


async def custom_sweep(sock, base, settings, traces, label, configuration, status):
    for workload in ("low", "near", "short", "burst"):
        for repetition in range(1, settings["repetitions"] + 1):
            manifest = dict(settings, **dict(status, engine="custom"), **configuration,
                            workload=workload, trace=workload)
            await run(sock, base, f"{label}-{workload}-{repetition}", traces[workload], manifest, repetition)


def best_chunk(medium):
    return min((key for key in medium if key != "whole"), key=lambda key: (sum(medium[key]) / len(medium[key]), key))


def frozen_run(base):
    import torch

    settings = json.loads((base / "settings.json").read_text())
    traces = json.loads((base / "traces.json").read_text())
    selection = json.loads((base / "selection.json").read_text())
    if settings["host"] != network.gethostname() or settings["gpu"] != torch.cuda.get_device_name():
        raise ValueError(f"expected {settings['gpu']} on {settings['host']}")
    settings["supplemental_job_id"] = os.environ.get("SLURM_JOB_ID")
    settings["source_sha256"] = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                 for name in settings["source_sha256"]}
    return settings, traces, selection


async def extend_sweep(base):
    """Fill the chunked comparison on the frozen trace if whole prefill won."""
    settings, traces, selection = frozen_run(base)
    if selection["policy"] != "whole":
        raise ValueError("the selected chunked policy already has a sweep")
    label = best_chunk(selection["per_run_short_p95_ms"])
    configuration = policy(int(label))
    async with server(settings, base, "custom", sys.executable, log_label="custom-sweep") as sock:
        status = await configure(sock, configuration, traces["warmup"], label)
        await custom_sweep(sock, base, settings, traces, label, configuration, status)
    save(base / "selection.json", dict(selection, comparison_policy=label))


async def repeat_reference(base, python):
    settings, traces, selection = frozen_run(base)
    await vllm_reference(base, settings, traces, selection["policy"], python)


async def main(base, vllm_python):
    import torch
    import yaml
    from transformers import AutoConfig, AutoTokenizer

    config = yaml.safe_load(Path("configs/default.yaml").read_text())
    benchmark = config["benchmark"]
    base.mkdir(parents=True, exist_ok=True)
    name = benchmark["model"]
    cfg = AutoConfig.from_pretrained(name, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=REVISION, local_files_only=True)
    block_size = config["cache"]["block_size"]
    blocks = 768
    cache_bytes = blocks * block_size * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 4
    settings = dict(host=network.gethostname(), gpu=torch.cuda.get_device_name(), model=name,
                    revision=REVISION, dtype="bfloat16", seed=benchmark["seed"], blocks=blocks,
                    block_size=block_size, cache_bytes=cache_bytes, shared_prefix_reuse=False,
                    context_limit=config["cache"]["max_seq_len"], active_cap=config["scheduler"]["max_batch_size"],
                    repetitions=2, requests_per_trace=12, transport="unix socket, newline-delimited token IDs")
    paths = [*Path("engine").glob("*.py"), *Path("scripts").glob("benchmark*.py"), Path("scripts/stage3.py")]
    settings["source_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    save(base / "settings.json", settings)

    raw, intervals = workloads(tokenizer, benchmark, settings["requests_per_trace"])
    warmup = [dict(raw["mixed"][0], budget=4, offset_ns=0),
              dict(next(r for r in raw["mixed"] if r["kind"] == "long"), key="warm-long", budget=4, offset_ns=0)]
    traces = {"warmup": warmup, "pilot": [dict(r, offset_ns=0) for r in raw["mixed"]]}
    burst = make_trace(tokenizer, benchmark)
    policies = {"whole": policy(), **{str(n): policy(n) for n in benchmark["chunk_sizes"]}}
    async with server(settings, base, "custom", sys.executable) as sock:
        async def measured(name, configuration, trace, workload, status, repetition=1, profile=False):
            manifest = dict(settings, **dict(status, engine="custom"), **configuration,
                            workload=workload, trace=workload)
            return await run(sock, base, name, trace, manifest, repetition, profile)

        status = await configure(sock, policies["whole"], warmup, "whole")
        pilot = await measured("pilot", policies["whole"], traces["pilot"], "pilot", status)
        rates = {k: pilot["completed_requests_s"] * factor
                 for k, factor in (("low", .3), ("medium", .65), ("near", .95))}
        rates["short"] = rates["medium"]
        for key, rate in rates.items():
            trace = raw["short" if key == "short" else "mixed"]
            traces[key] = [dict(r, offset_ns=round(t * 1e9 / rate))
                           for r, t in zip(trace, intervals, strict=True)]
        calibration = await replay(sock, tag_trace([dict(r, budget=16) for r in burst[:2]], "calibration"))
        burst[-1]["offset_ns"] = max(r["token_ns"][7] for r in calibration["requests"]) - calibration["start_ns"]
        traces["burst"] = burst
        save(base / "traces.json", traces)
        save(base / "frozen.json", dict(rates=rates, repetitions=settings["repetitions"],
                                      policy_selection="lowest mean per-run medium short-gap p95; ties by policy name"))

        medium = {k: [] for k in policies}
        for repetition in range(1, settings["repetitions"] + 1):
            labels = list(policies)
            for label in labels if repetition == 1 else labels[::-1]:
                configuration = policies[label]
                status = await configure(sock, configuration, warmup, label)
                metrics = await measured(f"{label}-medium-{repetition}", configuration, traces["medium"],
                                         "medium", status, repetition)
                medium[label].append(metrics["short_gap_p95_ms"])
        pick = min(medium, key=lambda key: (sum(medium[key]) / len(medium[key]), key))
        comparison = best_chunk(medium) if pick == "whole" else pick
        save(base / "selection.json", dict(policy=pick, comparison_policy=comparison, per_run_short_p95_ms=medium))
        controls = {"contiguous": dict(policies[pick], layout="contiguous"),
                    "static": dict(policies[pick], static_cohorts=True)}
        for label in ("whole", comparison):
            configuration = policies[label]
            status = await configure(sock, configuration, warmup, label)
            await custom_sweep(sock, base, settings, traces, label, configuration, status)
        for label, configuration in controls.items():
            status = await configure(sock, configuration, warmup, label)
            for repetition in range(1, settings["repetitions"] + 1):
                await measured(f"{label}-medium-{repetition}", configuration, traces["medium"],
                               "medium", status, repetition)

        configuration = policies[pick]
        status = await configure(sock, configuration, warmup, "profile", profile=True)
        traces["profile"] = [dict(r, budget=min(24, r["budget"]), offset_ns=0) for r in burst]
        save(base / "traces.json", traces)
        await measured("profile", configuration, traces["profile"], "profile", status, profile=True)
    await vllm_reference(base, settings, traces, pick, vllm_python)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--vllm-python")
    mode.add_argument("--extend-sweep", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    if args.reference_only:
        if args.vllm_python is None:
            parser.error("--reference-only requires --vllm-python")
        asyncio.run(repeat_reference(args.output, args.vllm_python))
    elif args.extend_sweep:
        asyncio.run(extend_sweep(args.output))
    else:
        asyncio.run(main(args.output, args.vllm_python))
