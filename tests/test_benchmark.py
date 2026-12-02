import asyncio
from types import SimpleNamespace

import torch

from engine.concurrent import ConcurrentEngine
from engine.paged import BlockPool, ContiguousPool
from scripts.benchmark_client import replay, serve_stream, summarize


def test_contiguous_pool_waits_for_a_large_enough_span():
    pool = ContiguousPool(6, 16)
    assert pool.reserve("a", 2)
    assert pool.reserve("b", 2)
    assert pool.reserve("c", 2)
    pool.release("a")
    pool.release("c")
    assert len(pool.free) == 4
    assert not pool.reserve("d", 3)
    pool.release("b")
    assert pool.reserve("d", 3)
    assert pool.extend("d", 33) == [0, 1, 2]


def test_stream_replay_uses_one_timestamp_per_received_token(tmp_path):
    async def generate(request):
        assert request["token_ids"] == [1, 2]
        yield {"tokens": [3, 4]}
        yield {"status": "completed"}

    async def run():
        socket = str(tmp_path / "bench.sock")
        server = await asyncio.start_unix_server(lambda r, w: serve_stream(r, w, generate), socket)
        trace = [dict(key="a", kind="short", token_ids=[1, 2], budget=2, offset_ns=0)]
        async with server:
            data = await replay(socket, trace)
        request = data["requests"][0]
        assert request["scheduled_ns"] <= request["submitted_ns"] <= request["token_ns"][0]
        assert request["token_ns"][0] == request["token_ns"][1] <= request["completed_ns"]
        assert summarize(data)["short_gap_count"] == 1
        assert summarize(data)["completed_tokens"] == 2

    asyncio.run(run())


def test_static_cohort_refills_only_after_all_members_finish():
    pool = BlockPool(8, 4)
    config = SimpleNamespace(max_position_embeddings=32, vocab_size=4)

    def forward(rows, inputs):
        for row, ids in zip(rows, inputs, strict=True):
            pool.extend(row.key, row.length + len(ids))
        return torch.ones(len(rows), config.vocab_size)

    backend = SimpleNamespace(pool=pool, model=SimpleNamespace(config=config), forward=forward)
    engine = ConcurrentEngine(backend, 32, 2, [], lambda event: None, static_cohorts=True)
    first = engine.submit("first", [1], 1)
    second = engine.submit("second", [1], 2)
    engine.step()
    assert first.state == "completed"

    late = engine.submit("late", [1], 1)
    engine.step()
    assert late.state == "queued" and second.state == "decoding"
    engine.step()
    assert late.state == "queued" and second.state == "completed"
    engine.step()
    assert late.state == "completed" and len(pool.free) == pool.count
