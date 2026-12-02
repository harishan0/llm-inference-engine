import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from engine.concurrent import ConcurrentEngine
from engine.paged import BlockPool, PagedModel


def test_chunked_prefill_continues_across_blocks_during_decode():
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
    )).eval()
    pool = BlockPool(8, 4)
    backend = PagedModel(model, pool)
    events = []
    prefill_logits = []
    forward = backend.forward

    def capture(rows, inputs):
        logits = forward(rows, inputs)
        for row, ids, scores in zip(rows, inputs, logits, strict=True):
            if row.key == "long" and row.state == "prefilling" and row.length + len(ids) == len(row.prompt):
                prefill_logits.append(scores)
        return logits

    backend.forward = capture
    baseline = ConcurrentEngine(backend, 32, 2, [], events.append)
    prompt = list(range(1, 9))
    expected = baseline.submit("long", prompt, 2)
    while baseline.active or baseline.queue:
        baseline.step()

    events.clear()
    engine = ConcurrentEngine(backend, 32, 2, [], events.append, chunk_size=3)
    short = engine.submit("short", [1, 2], 6)
    engine.step()
    assert len(short.tokens) == 1
    long = engine.submit("long", prompt, 2)
    for position in (3, 6):
        engine.step()
        assert long.length == position and not long.tokens
    assert len(short.tokens) == 3
    before_final = len(events)
    engine.step()
    assert long.length == len(prompt) and long.tokens == expected.tokens[:1]
    torch.testing.assert_close(prefill_logits[0], prefill_logits[1])
    assert [e["key"] for e in events[before_final:] if e["event"] == "token"] == ["short", "long"]
    assert [e["prefill_tokens"] for e in events if e["event"] == "iteration"] == [2, 3, 3, 2]
    while engine.active or engine.queue:
        engine.step()
    assert len(short.tokens) == short.budget and long.tokens == expected.tokens
    assert not pool.tables and len(pool.free) == pool.count and engine.committed == 0
