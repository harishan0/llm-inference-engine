# Single-GPU LLM inference engine

A PyTorch runtime for Qwen3 with paged KV storage and continuous batching. It tests whether decode-first chunked prefill can keep short requests streaming when a long prompt arrives.

This is a research runtime with greedy decoding and a local benchmark adapter. The Unix-socket interface assumes trusted local clients; it has no authentication or public serving API. Attention gathers cached tokens into PyTorch tensors rather than using a custom paged-attention kernel.

## Benchmark results

On a single RTX PRO 6000 Blackwell Max-Q with Qwen3-4B in BF16, 512-token prefill chunks reduced the longest short-stream pauses from **201–214 ms to 143–162 ms** when a long prompt arrived. The long request’s time to first token rose from **142–211 ms to 695–996 ms**. Whole prefill gave the custom engine the lowest short-stream p95 token gap at medium load.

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

Generated results and downloaded weights are excluded from Git. The PDFs summarize the measured runs; raw logs are not bundled. Model weights and third-party dependencies retain their own licenses.

The code is available under the [MIT License](LICENSE).
