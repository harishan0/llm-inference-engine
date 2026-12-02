"""Verify the paged engine on pinned weights and report the smoke workload's peaks."""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

from engine.concurrent import ConcurrentEngine
from engine.contiguous import ContiguousRequest
from engine.paged import BlockPool, PagedModel


@torch.inference_mode()
def verify(size):
    revision = {"1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                "4B": "1cfa9a7208912126459214e8b04321603b3df60c"}[size]
    torch.manual_seed(42)
    print(size, revision, "seed", 42, torch.__version__, torch.cuda.get_device_name(), torch.cuda.mem_get_info())
    model = AutoModelForCausalLM.from_pretrained(
        f"Qwen/Qwen3-{size}", revision=revision, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval().cuda()
    pool = BlockPool(6, 16)
    backend = PagedModel(model, pool)
    events = []
    engine = ConcurrentEngine(backend, 96, 3, [], events.append)
    raw_forward = backend.forward
    references = {}
    comparisons = []

    def checked_forward(rows, inputs):
        # Reverse decode rows to catch accidental dependence on the scheduler's order.
        logits = raw_forward(rows[::-1], inputs[::-1]).flip(0)
        for row, ids, scores in zip(rows, inputs, logits, strict=True):
            if row.length == 0:
                references[row.key] = ContiguousRequest(model, len(row.prompt) + row.budget)
            ref = references[row.key].forward(torch.tensor([ids], device="cuda"))[0]
            diff = (scores.float() - ref.float()).abs().max().item()
            comparisons.append(diff)
            print("parity", row.key, row.length, len(rows), diff, scores.argmax().item(), ref.argmax().item())
            torch.testing.assert_close(scores.float(), ref.float(), atol=0.5, rtol=0)
            assert scores.argmax().item() == ref.argmax().item()
        return logits

    backend.forward = checked_forward
    def step():
        engine.step()
        allocated = [b for table in pool.tables.values() for b in table]
        assert sorted(allocated + pool.free) == list(range(pool.count))
        assert len(allocated) <= engine.committed <= pool.count

    base = [785, 6722, 315, 9625, 374]
    def prompt(n):
        return ([11] * n + base)[-n:]

    a = engine.submit("a", prompt(15), 8)
    b = engine.submit("b", prompt(16), 4)
    c = engine.submit("c", prompt(17), 4)
    d = engine.submit("d", prompt(17), 2)
    q = engine.submit("q", prompt(1), 2)
    engine.cancel("q")
    assert q.state == "cancelled"
    assert engine.submit("impossible", prompt(96), 1).state == "rejected"
    step()
    assert d.state == "queued" and engine.committed == 6 and len(pool.free) == 5
    step()
    step()
    engine.cancel("c")
    assert c.state == "cancelled"
    step()
    assert d.tokens and a.state == "decoding"
    while engine.active or engine.queue:
        step()
    engine.cancel("a")
    assert all(r.state == "completed" and len(r.tokens) == r.budget for r in (a, b, d))
    engine.eos_ids.add(a.tokens[0])
    eos = engine.submit("eos", a.prompt, 8)
    step()
    assert eos.state == "eos" and len(eos.tokens) == 1
    assert not pool.tables and len(pool.free) == pool.count and engine.committed == 0
    assert max(e["decode_width"] for e in events if e["event"] == "iteration") >= 2
    for event in events:
        print(json.dumps(event))
    print("verified rows", len(comparisons), "max logit error", max(comparisons))

    return model


@torch.inference_mode()
def profile(model):
    # Reserve at most one quarter of observed free memory for KV during this probe.
    # Bound the pool at enough blocks for a maximum-length request and seven short streams.
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    cfg = model.config
    block_bytes = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 2 * 16
    blocks = min(279, free // (4 * block_bytes))
    if blocks < 8:
        raise RuntimeError(f"Insufficient headroom for eight streams: {free} bytes free")
    pool = BlockPool(blocks, 16)
    backend = PagedModel(model, pool)
    gather_bytes = []
    raw_forward = backend.forward

    def measured_forward(rows, ids):
        # Each layer materializes a rectangular K and V gather of this shape.
        history = max(row.length + len(tokens) for row, tokens in zip(rows, ids, strict=True))
        gather_bytes.append(2 * len(rows) * history * cfg.num_key_value_heads
                            * cfg.head_dim * backend.kv.element_size())
        return raw_forward(rows, ids)

    backend.forward = measured_forward
    context = min(4352, blocks * 16)
    events = []
    engine = ConcurrentEngine(backend, context, 8, [], events.append)
    print("free before pool", free, "blocks", blocks, "context", context)
    # Account for the nine output credits needed to keep the first stream
    # alive while the other seven whole prompts enter one per iteration.
    long_length = min(context, (blocks - 7) * 16) - 9
    for lengths, budget in (([context - 1], 1), ([long_length] + [7] * 7, 9)):
        events.clear()
        gather_bytes.clear()
        streams = [engine.submit(str(i), [11] * n, budget) for i, n in enumerate(lengths)]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        while engine.active or engine.queue:
            engine.step()
        assert all(r.state == "completed" for r in streams)
        assert len(pool.free) == blocks
        width = max(e["decode_width"] for e in events if e["event"] == "iteration")
        if len(lengths) > 1:
            assert width == 8
        print("profile", lengths, "max decode width", width, "pool bytes", backend.kv.nbytes,
              "largest gathered K+V bytes per layer", max(gather_bytes),
              "peak allocated", torch.cuda.max_memory_allocated(), "peak reserved",
              torch.cuda.max_memory_reserved(), "temporary above baseline",
              torch.cuda.max_memory_allocated() - baseline)


if __name__ == "__main__":
    profile(verify(sys.argv[1]))
