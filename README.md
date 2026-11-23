# Single-GPU LLM inference engine

Can short requests keep streaming when long agent prompts arrive? This project will compare whole-prompt prefill with bounded, decode-first chunked prefill on the same GPU and request trace. The [project brief](single-gpu-llm-inference-engine-brief.md) defines the scope, build order and release gates.

## Current state

The repository contains a Hugging Face GPT-2 CPU installation check. With the project dependencies installed, run `python scripts/setup.py`. The first run needs access to the GPT-2 checkpoint unless it is already cached.

[Runtime defaults](configs/default.yaml) describe the planned engine and benchmark. The smoke script runs independently. The custom forward path, scheduler and benchmark results are pending.

## Build order

0. Reproduce the CPU smoke and verify CUDA and BF16 in a one-GPU SLURM allocation. Record the assigned device and available memory.
1. Validate contiguous Qwen3-1.7B prefill and greedy decode against full-sequence and Hugging Face references. Check Qwen3-4B memory headroom early.
2. Add paged KV storage and memory-aware continuous batching. Verify request parity, cancellation and block reclamation.
3. Replay matched BF16 Qwen3-4B traces. Measure short-request p95 inter-token latency, long-request p95 time to first token and throughput. Compare cache layouts, batching and prefill policies, then benchmark vLLM at the same client boundary.
4. Publish the figures, reproducible commands, raw measurements and limitations.

Qwen3-8B is an optional capacity experiment. GPU type, KV pool size and performance claims require measurements on the assigned hardware.
