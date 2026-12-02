"""Regenerate the Stage 4 figures and CSV from the raw client results."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.benchmark_client import summarize


def read(path):
    return json.loads(path.read_text())


def collect(root):
    rows = []
    traces = read(root / "traces.json")
    for path in sorted(root.glob("*/manifest.json")):
        manifest = read(path)
        raw = read(path.with_name("client.json"))
        metrics = read(path.with_name("metrics.json"))
        for request, expected in zip(raw["requests"], traces[manifest["trace"]], strict=True):
            actual = (request["key"], request["kind"], request["budget"],
                      request["scheduled_ns"] - raw["start_ns"])
            planned = (f"{manifest['name']}/{expected['key']}", expected["kind"], expected["budget"],
                       expected["offset_ns"])
            if actual != planned:
                raise ValueError(f"{path.parent.name}: client replay differs from the frozen trace")
        for key, value in summarize(raw).items():
            if metrics.get(key) != value:
                raise ValueError(f"{path.parent.name}: raw data disagree for {key}")
        peak = max(s["memory_bytes"] for s in read(path.with_name("gpu-memory.json")))
        if metrics["peak_gpu_used_bytes"] != peak:
            raise ValueError(f"{path.parent.name}: sampled GPU peak disagrees with raw readings")
        rows.append(dict(run=manifest["name"], workload=manifest["workload"],
                         repetition=manifest["repetition"], layout=manifest.get("layout"),
                         chunk_size=manifest.get("chunk_size"), static_cohorts=manifest.get("static_cohorts"),
                         cache_bytes=manifest["cache_bytes"], **metrics))
    return rows


def save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def burst_figure(root, output, policies):
    fig, axes = plt.subplots(len(policies), 1, figsize=(8, 2.15 * len(policies)), sharex=True, squeeze=False)
    runs = [read(root / f"{label}-burst-1" / "client.json") for label in policies]
    longs = [next(r for r in data["requests"] if r["kind"] == "long") for data in runs]
    end = max((r["token_ns"][0] - r["scheduled_ns"]) / 1e6 for r in longs) + 200
    for ax, label, data, long in zip(axes[:, 0], policies, runs, longs, strict=True):
        anchor = long["scheduled_ns"]

        def ms(ns):
            return (ns - anchor) / 1e6

        for i, short in enumerate(r for r in data["requests"] if r["kind"] == "short"):
            if not short["token_ns"][0] < anchor < short["token_ns"][-1]:
                raise ValueError(f"{label}: long prompt did not arrive during {short['key']}")
            times = [ms(t) for t in short["token_ns"]]
            visible = [t for t in times if -400 <= t <= end]
            ax.scatter(visible, [i] * len(visible), marker="|", s=115, color="#176d81")
        ax.set(xlim=(-400, end), ylim=(-.5, 1.5), yticks=[0, 1],
               yticklabels=["Short stream 1", "Short stream 2"],
               title="Whole prompt" if label == "whole" else f"{label}-token chunks")
        ax.axvline(0, color="#555555", linestyle=":", label="Long scheduled arrival")
        ax.axvline(ms(long["token_ns"][0]), color="#bd561e", linestyle="--", label="Long first token")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[-1, 0].set_xlabel("Client time from scheduled long arrival (ms)")
    fig.tight_layout()
    save(fig, output / "burst-timeline.png")


def values(rows, policy, workload, metric):
    prefix = f"{policy}-{workload}-"
    return [r[metric] for r in rows if r["run"].startswith(prefix) and r[metric] is not None]


def draw_ranges(ax, x, ys, label):
    center = [mean(y) for y in ys]
    errors = [[c - min(y) for c, y in zip(center, ys, strict=True)],
              [max(y) - c for c, y in zip(center, ys, strict=True)]]
    ax.errorbar(x, center, yerr=errors, marker="o", capsize=4, label=label)


def load_figure(root, output, rows, policies):
    rates = read(root / "frozen.json")["rates"]
    workloads = ("low", "medium", "near")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (metric, ylabel) in zip(axes, (
        ("short_gap_p95_ms", "Short-stream p95 gap (ms)"),
        ("long_ttft_p95_ms", "Long-request p95 TTFT (ms)"),
        ("output_tokens_s", "Completed output tokens/s"),
    ), strict=True):
        for policy in policies:
            draw_ranges(ax, [rates[k] for k in workloads], [values(rows, policy, k, metric) for k in workloads],
                        "Whole" if policy == "whole" else f"{policy} tokens")
        ax.set(xlabel="Target offered requests/s", ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.tight_layout()
    save(fig, output / "load-sweep.png")


def ablation_figure(output, rows, pick):
    policies = (pick, "contiguous", "static", "vllm")
    labels = ("Paged continuous", "Contiguous continuous", "Paged static", "vLLM")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (metric, ylabel) in zip(axes, (
        ("short_gap_p95_ms", "Short-stream p95 gap (ms)"),
        ("long_ttft_p95_ms", "Long-request p95 TTFT (ms)"),
        ("output_tokens_s", "Completed output tokens/s"),
    ), strict=True):
        for i, (policy, label) in enumerate(zip(policies, labels, strict=True)):
            ys = values(rows, policy, "medium", metric)
            if ys:
                draw_ranges(ax, [i], [ys], label)
        ax.set(xticks=range(len(labels)), xticklabels=labels, ylabel=ylabel)
        ax.tick_params(axis="x", labelrotation=30)
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    save(fig, output / "cache-batching-ablation.png")


def main(root):
    rows = collect(root)
    output = root / "figures"
    output.mkdir(exist_ok=True)
    with (output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selection = read(root / "selection.json")
    comparison = selection.get("comparison_policy", selection["policy"])
    policies = list(dict.fromkeys(("whole", comparison)))
    burst_figure(root, output, policies)
    load_figure(root, output, rows, policies)
    ablation_figure(output, rows, selection["policy"])
    print(f"Verified {len(rows)} runs against raw client data and regenerated figures in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
