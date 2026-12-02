import pytest

from engine.paged import BlockPool


def test_exhaustion_and_reuse():
    pool = BlockPool(2, 16)
    for n in (15, 16):
        assert pool.extend("a", n) == [1]
    assert pool.extend("a", 17) == [1, 0]
    with pytest.raises(ValueError):
        pool.extend("b", 1)
    assert "b" not in pool.tables
    pool.release("a")
    assert pool.extend("b", 17) == [0, 1]
    pool.release("b")
    pool.release("b")
    assert sorted(pool.free) == [0, 1]


def test_fifo_waits_for_credits_even_with_an_open_slot():
    from types import SimpleNamespace

    import torch
    from engine.concurrent import ConcurrentEngine

    pool = BlockPool(3, 16)
    cfg = SimpleNamespace(max_position_embeddings=128, vocab_size=10)
    backend = SimpleNamespace(pool=pool, model=SimpleNamespace(config=cfg))

    def forward(rows, inputs):
        for r, ids in zip(rows, inputs, strict=True):
            pool.extend(r.key, r.length + len(ids))
        return torch.ones(len(rows), cfg.vocab_size)

    backend.forward = forward
    events = []
    engine = ConcurrentEngine(backend, 128, 8, [], events.append)
    assert engine.submit("too-large", [1] * 48, 1).state == "rejected"
    first = engine.submit("first", [1] * 16, 2)
    second = engine.submit("second", [2] * 16, 2)
    third = engine.submit("third", [3], 1)
    engine.step()
    assert first.tokens == [0] and second.state == third.state == "queued"
    assert engine.committed == 2 and len(pool.free) == 2
    engine.step()
    assert first.state == "completed"
    engine.step()
    assert second.tokens == [0] and third.state == "prefilling"
    engine.cancel("third")
    engine.step()
    assert second.tokens == [0, 0] and third.state == "cancelled"
    assert sorted(pool.free) == [0, 1, 2] and engine.committed == 0
