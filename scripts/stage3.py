"""Replay a controlled Qwen3 burst with whole and decode-first chunked prefill."""
import json
import random
import sys
from pathlib import Path
from time import monotonic_ns, sleep

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.concurrent import ConcurrentEngine
from engine.paged import BlockPool, PagedModel


REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


def make_trace(tokenizer, config):
    rng = random.Random(config["seed"])
    contexts = {
        "short": "Tool result: the document was found and its checksums matched the expected values. ",
        "long": "Previous observations: the inventory query finished, dependencies were recorded, "
                "and the remaining entries were grouped by status for the next request. ",
    }
    trace = []
    for key, kind in (("short-1", "short"), ("short-2", "short"), ("long", "long")):
        length = rng.randint(*config[f"{kind}_prompt_tokens"])
        if kind == "long" and length % 16 == 0:
            length += 1 if length < config["long_prompt_tokens"][1] else -1
        budget = rng.randint(*config["output_tokens"])
        end = tokenizer.encode(
            "Task: give a numbered list of all the observations above.\nAnswer:\n",
            add_special_tokens=False,
        )
        context = tokenizer.encode(contexts[kind], add_special_tokens=False)
        ids = (context * (length // len(context) + 1))[:length - len(end)] + end
        trace.append(dict(key=key, kind=kind, token_ids=ids, budget=budget, offset_ns=0))
    return trace


def replay(backend, limits, trace, chunk_size):
    events = []
    engine = ConcurrentEngine(backend, *limits, [], events.append, chunk_size=chunk_size)
    pending = iter(trace)
    item = next(pending, None)
    requests = {}
    start = monotonic_ns()
    while item or engine.active or engine.queue:
        while item and monotonic_ns() - start >= item["offset_ns"]:
            requests[item["key"]] = engine.submit(item["key"], item["token_ids"], item["budget"])
            assert requests[item["key"]].state != "rejected", item["key"]
            item = next(pending, None)
        if engine.active or engine.queue:
            engine.step()
        elif item:
            sleep(max(0, item["offset_ns"] - (monotonic_ns() - start)) / 1e9)
    assert all(r.state == "completed" and len(r.tokens) == r.budget for r in requests.values())
    assert not backend.pool.tables and len(backend.pool.free) == backend.pool.count
    return start, events, {key: r.tokens for key, r in requests.items()}


def token_times(events, key):
    return [e["time_ns"] for e in events if e["event"] == "token" and e["key"] == key]


def summarize(start, events, trace):
    long = trace[-1]
    scheduled = start + long["offset_ns"]
    actual = next(e["time_ns"] for e in events if e["event"] == "arrival" and e["key"] == long["key"])
    admission = next(e["time_ns"] for e in events if e["event"] == "admission" and e["key"] == long["key"])
    first = token_times(events, long["key"])[0]
    result = {
        "long_arrival_lag_ms": (actual - scheduled) / 1e6,
        "long_ttft_ms": (first - scheduled) / 1e6,
        "short_streams": {},
    }
    for item in trace[:-1]:
        times = token_times(events, item["key"])
        assert times[0] < scheduled <= actual < times[-1], (item["key"], "long arrival missed short decode")
        pairs = list(zip(times, times[1:]))
        result["short_streams"][item["key"]] = {
            "arrival_gap_ms": next((b - a) / 1e6 for a, b in pairs if a <= actual < b),
            "max_gap_during_long_prefill_ms": max((b - a) / 1e6 for a, b in pairs
                                                  if a < first and b > admission),
        }
    return result


def first_differences(reference, outputs):
    return {
        key: next((dict(index=i, whole=a, chunked=b)
                   for i, (a, b) in enumerate(zip(expected, outputs[key], strict=True)) if a != b), None)
        for key, expected in reference.items()
    }


def main(out, saved_trace=None):
    config = yaml.safe_load(Path("configs/default.yaml").read_text())
    benchmark = config["benchmark"]
    name = benchmark["model"]
    sizes = [None, *benchmark["chunk_sizes"]]
    limits = (config["cache"]["max_seq_len"], config["scheduler"]["max_batch_size"])
    block_size = config["cache"]["block_size"]
    torch.manual_seed(benchmark["seed"])
    tokenizer = AutoTokenizer.from_pretrained(name, revision=REVISION, local_files_only=True)
    free, total = torch.cuda.mem_get_info()
    if free < 12 * 1024**3:
        raise RuntimeError(f"Stage 3 requires 12 GiB of free GPU memory for the 4B model and workspace: {free} bytes free")
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=REVISION, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval().cuda()
    trace = json.loads(saved_trace.read_text()) if saved_trace else make_trace(tokenizer, benchmark)
    blocks = sum((len(r["token_ids"]) + r["budget"] + block_size - 1) // block_size for r in trace)
    backend = PagedModel(model, BlockPool(blocks, block_size))
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(model=name, revision=REVISION, dtype=str(model.dtype), torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(), free_bytes=free, total_bytes=total, seed=benchmark["seed"],
                    block_size=block_size, blocks=blocks, context_limit=limits[0], active_cap=limits[1],
                    chunk_sizes=sizes, shared_prefix_reuse=False)
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    # Warm the long prefill on each policy, then calibrate a single wall-clock offset on the short burst.
    for size in sizes:
        replay(backend, limits, [dict(trace[-1], offset_ns=0, budget=1)], size)
    if not saved_trace:
        start, events, _ = replay(backend, limits, [dict(r, budget=20) for r in trace[:-1]], None)
        trace[-1]["offset_ns"] = max(token_times(events, r["key"])[11] for r in trace[:-1]) - start
    (out / "trace.json").write_text(json.dumps(trace) + "\n")
    print("settings", settings)
    print("trace", [(r["key"], len(r["token_ids"]), r["budget"], r["offset_ns"]) for r in trace])

    summaries = []
    reference = None
    for repeat, order in enumerate((sizes, sizes[::-1]), 1):
        for size in order:
            label = f"{repeat}-{'whole' if size is None else size}"
            print("running", label)
            start, events, outputs = replay(backend, limits, trace, size)
            with (out / f"{label}.jsonl").open("w") as log:
                for event in events:
                    event["offset_ns"] = event["time_ns"] - start
                    log.write(json.dumps(event) + "\n")
            if reference is None:
                reference = outputs
            summary = dict(run=label, first_token_differences=first_differences(reference, outputs),
                           **summarize(start, events, trace))
            summaries.append(summary)
            print(json.dumps(summary))
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
