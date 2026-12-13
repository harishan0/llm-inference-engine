"""Local token streaming service for the custom scheduler and vLLM."""
import argparse
import asyncio
import json
import os
from collections import defaultdict
from time import monotonic_ns

from scripts.benchmark_client import serve_stream


class CudaTimings:
    def __init__(self, torch):
        self.torch = torch
        self.samples = defaultdict(list)

    def measure(self, kind, fn, *args):
        start = self.torch.cuda.Event(enable_timing=True)
        end = self.torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn(*args)
        end.record()
        self.samples[kind].append((start, end))
        return result

    def report(self):
        self.torch.cuda.synchronize()
        return {key: [start.elapsed_time(end) for start, end in pairs]
                for key, pairs in self.samples.items()}


class CustomService:
    def __init__(self, args):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        if cap := os.getenv("CAPACITY_ALLOC_GIB"):
            torch.cuda.set_per_process_memory_fraction(int(cap) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.manual_seed(args.seed)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation="sdpa",
        ).eval().cuda()
        self.args = args
        self.loop = asyncio.get_running_loop()
        self.inbox = asyncio.Queue()
        self.streams = {}
        self.events = []
        self.lock = asyncio.Lock()
        self.engine = None
        self.worker = asyncio.create_task(self.work())

    def record(self, event):
        self.events.append(event)
        key = event["key"]
        kind = event["event"]
        if kind == "token":
            message = {"tokens": [event["token"]]}
        elif kind in {"completed", "rejected", "failed"}:
            message = {"status": kind}
        else:
            return
        self.loop.call_soon_threadsafe(self.streams[key].put_nowait, message)

    def configure(self, request):
        from engine.concurrent import ConcurrentEngine
        from engine.paged import BlockPool, ContiguousPool, PagedModel

        if self.engine and (self.engine.active or self.engine.queue):
            raise RuntimeError("configure requires a drained engine")
        self.engine = None
        pool_type = ContiguousPool if request["layout"] == "contiguous" else BlockPool
        pool = pool_type(request.get("pool_blocks", self.args.blocks), self.args.block_size)
        backend = PagedModel(self.model, pool)
        self.engine = ConcurrentEngine(
            backend, self.args.context_limit, request.get("cap", self.args.active_cap), [], self.record,
            chunk_size=request["chunk_size"], static_cohorts=request["static_cohorts"],
        )
        if request.get("graph"):
            backend.capture_decode(self.engine.active_cap, self.args.context_limit)
        if lengths := request.get("prefill_graphs"):
            backend.capture_prefill(lengths)
        self.trim_cache = request.get("trim_cache", False)
        self.wait = request.get("wait_ms", 0) / 1000
        self.timing = CudaTimings(self.torch) if request.get("profile") else None
        if self.timing:
            forward = backend.forward
            read = pool.read

            def timed_forward(rows, ids):
                kind = "prefill" if rows[0].state == "prefilling" else "decode"
                return self.timing.measure(kind, forward, rows, ids)

            def timed_read(cache, indices, offsets):
                return self.timing.measure("gather", read, cache, indices, offsets)

            backend.forward = timed_forward
            pool.read = timed_read
        return {"torch": self.torch.__version__, "cache_bytes": backend.kv.nbytes, "blocks": pool.count}

    def turn(self, submissions):
        for item in submissions:
            self.engine.submit(item["key"], item["token_ids"], item["budget"])
        if self.engine.active or self.engine.queue:
            self.engine.step()

    async def work(self):
        while True:
            incoming = []
            if self.engine is None or not (self.engine.active or self.engine.queue):
                incoming.append(await self.inbox.get())
                if self.wait:
                    await asyncio.sleep(self.wait)
            async with self.lock:
                while not self.inbox.empty():
                    incoming.append(self.inbox.get_nowait())
                try:
                    await asyncio.to_thread(self.turn, incoming)
                except Exception as exc:
                    for stream in self.streams.values():
                        stream.put_nowait({"status": "error", "detail": repr(exc)})
                    raise

    async def generate(self, request):
        if operation := request.get("operation"):
            async with self.lock:
                if operation == "configure":
                    yield self.configure(request)
                elif operation == "reset":
                    self.events.clear()
                    if self.trim_cache:
                        self.torch.cuda.empty_cache()
                    self.torch.cuda.reset_peak_memory_stats()
                    yield {}
                elif operation == "stats":
                    yield dict(events=self.events.copy(), peak_allocated_bytes=self.torch.cuda.max_memory_allocated(),
                               peak_reserved_bytes=self.torch.cuda.max_memory_reserved(),
                               timings_ms=self.timing.report() if self.timing else None)
            return

        key = request["key"]
        stream = self.streams[key] = asyncio.Queue()
        try:
            self.inbox.put_nowait(request)
            while True:
                result = await stream.get()
                yield result
                if "status" in result:
                    break
        finally:
            del self.streams[key]


class VllmService:
    def __init__(self, args):
        import torch
        import vllm
        from vllm import AsyncEngineArgs, SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.v1.metrics.loggers import StatLoggerBase

        self.events = []
        events = self.events

        class SchedulerLog(StatLoggerBase):
            def __init__(self, vllm_config, engine_index=0):
                pass

            def log_engine_initialized(self):
                pass

            def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
                if scheduler_stats:
                    events.append(dict(event="iteration", time_ns=monotonic_ns(),
                                       running=scheduler_stats.num_running_reqs,
                                       queue_depth=scheduler_stats.num_waiting_reqs,
                                       kv_usage=scheduler_stats.kv_cache_usage))

        self.sampling = SamplingParams
        self.delta = RequestOutputKind.DELTA
        self.args = args
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=args.model, revision=args.revision, tokenizer_revision=args.revision,
            skip_tokenizer_init=True, dtype="bfloat16", max_model_len=args.context_limit,
            block_size=args.block_size, kv_cache_memory_bytes=args.cache_bytes,
            max_num_seqs=args.active_cap, max_num_batched_tokens=4096,
            enable_prefix_caching=False, enable_chunked_prefill=True, seed=args.seed,
        ), stat_loggers=[SchedulerLog])
        cfg = self.engine.vllm_config
        self.settings = dict(vllm=vllm.__version__, torch=torch.__version__, cache_bytes=args.cache_bytes,
                             blocks=cfg.cache_config.num_gpu_blocks,
                             enforce_eager=cfg.model_config.enforce_eager,
                             async_scheduling=cfg.scheduler_config.async_scheduling, max_num_batched_tokens=4096,
                             prefix_caching=False, chunked_prefill=True, flashinfer_sampler=False,
                             scheduling_policy=cfg.scheduler_config.policy)

    async def generate(self, request):
        if operation := request.get("operation"):
            if operation == "configure":
                yield self.settings
            elif operation == "reset":
                self.events.clear()
                yield {}
            elif operation == "stats":
                yield dict(events=self.events.copy())
            return
        key = request["key"]
        if len(request["token_ids"]) + request["budget"] > self.args.context_limit:
            yield {"status": "rejected"}
            return
        self.events.append(dict(event="arrival", key=key, time_ns=monotonic_ns()))
        sampling = self.sampling(temperature=0, max_tokens=request["budget"],
                                 ignore_eos=True, detokenize=False, output_kind=self.delta)
        async for output in self.engine.generate({"prompt_token_ids": request["token_ids"]}, sampling, key):
            tokens = output.outputs[0].token_ids
            if tokens:
                self.events.append(dict(event="token_chunk", key=key, tokens=list(tokens), time_ns=monotonic_ns()))
                yield {"tokens": list(tokens)}
        self.events.append(dict(event="completed", key=key, time_ns=monotonic_ns()))
        yield {"status": "completed"}


async def main(args):
    service = CustomService(args) if args.engine == "custom" else VllmService(args)
    server = await asyncio.start_unix_server(lambda r, w: serve_stream(r, w, service.generate), args.socket)
    try:
        async with server:
            await server.serve_forever()
    finally:
        if args.engine == "vllm":
            service.engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("socket", "engine", "model", "revision"):
        parser.add_argument(f"--{option}", required=True)
    for option in ("seed", "blocks", "block-size", "context-limit", "active-cap", "cache-bytes"):
        parser.add_argument(f"--{option}", required=True, type=int)
    asyncio.run(main(parser.parse_args()))
