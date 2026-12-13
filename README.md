# Single-GPU LLM inference engine

A PyTorch runtime for Qwen3 with paged KV storage and continuous batching. The benchmarks measure streaming capacity under latency limits and how long prompts affect active streams.

This is a research runtime with greedy decoding and a local benchmark adapter. The Unix-socket interface assumes trusted local clients; it has no authentication or public serving API. Attention gathers cached tokens into PyTorch tensors rather than using a custom paged-attention kernel.

## Benchmark results

**Continuous batching sustained 2.267 requests/s versus 0.300 for fixed batches (7.56×)** on one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition with Qwen3-4B in BF16. These are the highest tested rates that passed all three held-out trials on the mixed-length workload below. At 2.267 requests/s, 1,997 of 2,040 paged requests met both limits (first token within 750 ms and per-request p95 token gap at most 50 ms). Sampled peak device use was 12.31 GiB.

Both continuous KV layouts reached the same rate. In a separate short-output experiment, continuous admission improved time to first token but increased pooled p95 token gaps. The original burst test found that 512-token prefill chunks shortened the longest pauses from 201–214 ms to 143–162 ms at the cost of a later first token for the long request.

[Benchmark findings (PDF)](docs/findings.pdf) · [Benchmark method (PDF)](docs/benchmark-method.pdf)

## Engine

- The [forward path](engine/contiguous.py) reuses the pretrained Qwen3 layers and implements causal attention, rotary positions, a BF16 KV cache, and greedy generation. The contiguous single-request path provides the parity reference.
- The [paged cache](engine/paged.py) assigns physical blocks on demand, gathers each request’s valid history for attention, and returns its blocks when the request retires. The benchmark checks contiguous and paged allocation with the same attention path and cache budget.
- The [scheduler](engine/concurrent.py) reserves FIFO admission credits against each request’s prompt-plus-output budget. Whole-prefill mode processes one admitted prompt before a batched decode. Chunked mode advances ready decodes first, then processes one bounded prompt chunk. Both modes emit the first token after prefill completes.
- The [benchmark adapter](scripts/benchmark_server.py) streams token IDs for both engines over the same local Unix-socket protocol. The independent client records scheduled arrival, submission, token receipt, and completion.

## Reproduce

Use Python 3.12 on Linux, starting from the repository root. The CPU path installs a CPU-only PyTorch wheel. Correctness tests use tiny randomly initialized models and need no checkpoint download. The separate GPT-2 installation smoke uses the checkpoint cache when available and otherwise fetches GPT-2.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
.venv/bin/python -m pip install -r requirements.txt -c constraints.txt
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests
OMP_NUM_THREADS=1 .venv/bin/python scripts/setup.py
```

`constraints.txt` records the tested direct dependency versions; it is not a complete transitive lockfile. CPU CI runs the correctness tests on pushes and pull requests.

For GPU checks, install a CUDA-enabled PyTorch 2.15.0 build in the project’s `.venv` before installing the other requirements with the same constraints. Cache the pinned checkpoints where the GPU jobs can read them. Use a separate Python environment with vLLM 0.30.0 for the reference; do not apply the custom engine's constraints to that environment. The batch scripts run offline. Pick a node exposing one full GPU with enough free memory when running the 4B workloads. Adjust Slurm partition/account options for your cluster. `configs/default.yaml` documents planned defaults; the stage scripts define their own settings and do not read it.

| Checkpoint | Revision |
| --- | --- |
| GPT-2 | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` |

To populate an empty cache from a login node, download the named checkpoint files before submitting the jobs.

```bash
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

revisions = {
    "gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
}
for model, revision in revisions.items():
    snapshot_download(model, revision=revision, allow_patterns=["*.json", "*.safetensors", "merges.txt"])
PY
```

```bash
mkdir -p results/stage-{0,1,2,3,4}
sbatch --wait scripts/setup-smoke.sbatch
sbatch --wait scripts/stage1.sbatch 1.7B 4B
sbatch --wait scripts/stage2.sbatch 4B
sbatch --wait scripts/stage3.sbatch
sbatch --wait --nodelist=GPU_NODE scripts/stage4.sbatch /path/to/vllm-env/bin/python
```

Stage 3 calibrates a burst on the assigned GPU. Replace `GPU_NODE` with your Slurm node name. To generate plots from a new Stage 4 run, pass its output directory to `benchmark_report`.

```bash
.venv/bin/python -m scripts.benchmark_report "results/stage-4/<job-id>"
```

### Paired streaming ITL experiment

Use a full, idle, single-GPU node with the cached 4B revision above. These jobs reuse the Stage 4 socket client, scheduler and cache layouts. The experiment adds a fixed-cohort wait and size sweep, optional CUDA graph replay for single-token forwards, and an all-stream report. The examples use the measured Slurm node. Replace gpu-8-vm in commands and launch scripts on other clusters.

```bash
mkdir -p results/itl
for mode in smoke sweep initial round final soak; do
    sbatch --wait -w gpu-8-vm scripts/itl.sbatch "$mode" || break
done
```

Tuning uses seed 42. The round compares eager and replay in both orders. Final runs alternate order on seeds 51–53 with replay for every variant. The follow-up soak pairs fixed and paged at 8 requests/s (240 requests, seed 54). Fixed admits up to eight queued requests when the previous cohort drains, with zero extra wait. Continuous admits at step boundaries. All use whole prefill, BF16, greedy fixed budgets (12–24 tokens, EOS ignored), 640 preallocated 16-token blocks and 1,280-token contexts. The pool limits KV capacity only. Each final trace has 64 arrivals with normalized exponential spacing, 75% short prompts (64–192 tokens) and 25% long (512–1,024).

Each job writes traces, `summary.json` and `aggregate.json` under `results/itl/<job-id>/`. Per-run directories contain manifests, client timestamps, engine events, memory samples and metrics. ITL pools within-stream receipt gaps in ms. TTFT and end-to-end latency start at submission. Throughput includes drain. Each quarter of the submission span records cumulative completions and outstanding requests in `completed_outstanding`. Compare sampled device use with PyTorch peak reserved bytes. The device sampler can miss brief spikes.

### Streaming capacity

The capacity driver starts and stops the custom Unix-socket service on the allocated GPU. Use the same CUDA environment and pinned offline weights as above. Each trial specifies `seed:requests_per_second:variants`. The labels `f4` and `f8` select fixed cohorts, `c` selects continuous contiguous allocation and `p` selects continuous paging. Suffix `w` adds 50 ms of idle wait, `g` enables whole-prompt CUDA graphs and `_N` sets the KV block count. Decode graphs are enabled except for the smoke reference `eager`.

```bash
mkdir -p results/capacity
sbatch --wait -w gpu-8-vm -t 5 scripts/capacity.sbatch smoke 70:2:f8,p,eager
sbatch --wait -w gpu-8-vm scripts/capacity.sbatch dev 70:1:f4,f8w,f4w,f8,p 70:2:p,c 70:3:c,p 70:0.3:f8 70:0.5:f8
sbatch --wait -w gpu-8-vm scripts/capacity.sbatch round 70:2:p,pg 70:2.5:pg,p 70:3:p,pg 70:2.25:pg,p
sbatch --wait -w gpu-8-vm scripts/capacity.sbatch dev 70:0.3:f8g,f8gw 70:0.3333333333333333:f8gw,f8g
bash scripts/capacity_validate.sh
# After validation completes
bash scripts/capacity_pressure.sh
```

Use `sbatch -w gpu-8-vm -t 5 scripts/capacity.sbatch check "results/capacity/$ROUND_JOB/70-2.0-pg"` for matched-schedule replay. Run `.venv/bin/python -m scripts.capacity_report results/capacity/{8461..8469} results/capacity/{8479..8481}` with your validation job IDs to rebuild `results/capacity/curve.json` and `summary.json`.

Validation uses evenly spaced arrivals and shuffles each 20-request block (10 × 256→64, 7 × 1024→128, 3 × 2048→256). The benchmark uses BF16 greedy decoding with fixed budgets and no prefix sharing. After at least 12 seconds of lead-in, every scheduled request counts, including drain completions. A pass requires ≥95% joint attainment of TTFT ≤750 ms and per-request nearest-rank p95 token gap ≤50 ms, <1% failures, delivered load within 1%, window completions ≥95% of offered rate, and second-half mean queue depth at most one above the first half. The device budget is 16 GiB with a 14 GiB PyTorch allocator cap. Inspect `capacity.json`, `timeline.json`, `outcomes.json` and raw Stage 4 files under each run. The pressure sweep is a shorter, single-seed diagnostic.

Generated results and downloaded weights are excluded from Git. The PDFs summarize the measured runs; raw logs are not bundled. Model weights and third-party dependencies retain their own licenses.

The code is available under the [MIT License](LICENSE).
