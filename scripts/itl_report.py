"""Audit completed socket replays and summarize all streamed tokens."""
import json
from bisect import bisect_right
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from scripts.benchmark_client import percentile95


def read(path):
    return json.loads(path.read_text())


def summarize_run(run, trace):
    stats = read(run / "metrics.json")
    data = read(run / "client.json")
    requests = data["requests"]
    events = [json.loads(line) for line in (run / "engine.jsonl").read_text().splitlines()]
    steps = [e for e in events if e["event"] == "iteration"]
    emitted = defaultdict(list)
    for event in events:
        if event["event"] == "token":
            emitted[event["key"]].append(event["token"])
    expected = sorted(run.name + "/" + item["key"] for item in trace)
    for kind in ("arrival", "completed"):
        assert sorted(e["key"] for e in events if e["event"] == kind) == expected
    for r, item in zip(requests, trace, strict=True):
        assert r["key"] == run.name + "/" + item["key"]
        assert r["status"] == "completed" and r["chunk_sizes"] == [1] * item["budget"]
        assert emitted[r["key"]] == r["token_ids"]
        assert r["scheduled_ns"] == data["start_ns"] + item["offset_ns"]

    gaps = [(b - a) / 1e6 for r in requests for a, b in zip(r["token_ns"], r["token_ns"][1:])]
    ttft = [(r["token_ns"][0] - r["submitted_ns"]) / 1e6 for r in requests]
    e2e = [(r["completed_ns"] - r["submitted_ns"]) / 1e6 for r in requests]
    for name, values in (("itl", gaps), ("ttft", ttft), ("e2e", e2e)):
        stats[name + "50"] = median(values)
        stats[name + "95"] = percentile95(values)

    # With whole prefill, the first token marks the end of a prompt forward.
    first = sorted(r["token_ns"][0] for r in requests)
    overlap = [(b - a) / 1e6 for r in requests for a, b in zip(r["token_ns"], r["token_ns"][1:])
               if bisect_right(first, a) < bisect_right(first, b)]
    stats["gaps_with_other_first"] = len(overlap)
    stats["tail_gaps"] = sum(g >= stats["itl95"] for g in gaps)
    stats["tail_with_other_first"] = sum(g >= stats["itl95"] for g in overlap)

    start = min(r["submitted_ns"] for r in requests)
    end = max(r["submitted_ns"] for r in requests)
    windows = []
    for i in range(1, 5):
        t = start + (end - start) * i // 4
        done = sum(r["completed_ns"] <= t for r in requests)
        windows.append([done, sum(r["submitted_ns"] <= t for r in requests) - done])
    for kind, mixed in (("mixed", True), ("decode", False)):
        durations = [(b["time_ns"] - a["time_ns"]) / 1e6 for a, b in zip(steps, steps[1:])
                     if b["decode_width"] and bool(b["prefill_tokens"]) == mixed]
        stats[kind + "_steps"] = len(durations)
        stats[kind + "_median_ms"] = median(durations) if durations else None
    # Stage 4 raises on transport errors and timeout. Only audited, complete runs reach here.
    stats.update(delivered=(len(requests) - 1) * 1e9 / (end - start), completed_outstanding=windows,
                 drain_s=(data["end_ns"] - end) / 1e9, gaps=len(gaps), failures=0, timeouts=0)
    return stats, [r["token_ids"] for r in requests]


def aggregate(rows):
    """Equal-weight per-seed means, observed maxima, and summed sample counts."""
    groups = defaultdict(list)
    for name, stats in rows.items():
        groups[name.split("-", 1)[1]].append(stats)
    result = {}
    for key, runs in groups.items():
        result[key] = dict(
            runs=len(runs),
            means={k: mean(r[k] for r in runs) for k in (
                "itl50", "itl95", "gain", "ttft50", "ttft95", "e2e50", "e2e95",
                "delivered", "completed_requests_s", "output_tokens_s")},
            maxima={k: max((r[k] for r in runs if r.get(k) is not None), default=None) for k in (
                "peak_gpu_used_bytes", "peak_torch_allocated_bytes", "peak_reserved_bytes",
                "peak_queue_depth", "drain_s", "max_submit_lag_ms")},
            totals={k: sum(r[k] for r in runs) for k in (
                "completed", "completed_tokens", "gaps", "failures", "timeouts", "changed_sequences",
                "fragmentation_waits", "gaps_with_other_first", "tail_gaps", "tail_with_other_first")},
        )
    return result


def report(folder):
    rows = {}
    tokens = {}
    for path in sorted(folder.glob("*/metrics.json")):
        name = path.parent.name
        prefix = name.rsplit("-", 1)[0]
        rows[name], tokens[name] = summarize_run(path.parent, read(folder / f"{prefix}.json"))
    if not rows:
        raise ValueError(f"No completed replays in {folder}")
    print("run ITL50 ITL95 TTFT95 E2E95 req/s tok/s delivered queue_max changed GiB gain%")
    for name, stats in rows.items():
        prefix = name.rsplit("-", 1)[0]
        labels = ("control", "before") if name.endswith(("-repeat", "-control")) else ("fixed", "before")
        ref = next((prefix + "-" + label for label in labels if prefix + "-" + label in rows), name)
        stats["reference"] = ref
        stats["changed_sequences"] = sum(a != b for a, b in zip(tokens[ref], tokens[name], strict=True))
        stats["gain"] = 100 * (1 - stats["itl95"] / rows[ref]["itl95"])
        fields = ("itl50", "itl95", "ttft95", "e2e95", "completed_requests_s", "output_tokens_s",
                  "delivered", "peak_queue_depth", "changed_sequences")
        print(name, *(round(stats[k], 2) for k in fields),
              round(stats["peak_gpu_used_bytes"] / 2**30, 2), round(stats["gain"], 1))
    (folder / "aggregate.json").write_text(json.dumps(aggregate(rows), indent=2) + "\n")
    (folder / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        report(Path(folder))
