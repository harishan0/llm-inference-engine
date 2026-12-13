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


def test_itl_report_pools_only_within_request_gaps(tmp_path):
    import json
    from scripts.itl_report import report

    trace = [dict(key=str(i), budget=n, offset_ns=i * 100_000_000)
             for i, n in enumerate((2, 3))]
    (tmp_path / "42-5.json").write_text(json.dumps(trace))
    for variant, delay in (("fixed", 4), ("paged", 3)):
        run = tmp_path / f"42-5-{variant}"
        run.mkdir()
        events, requests = [], []
        for item in trace:
            key = run.name + "/" + item["key"]
            tokens = list(range(item["budget"]))
            start = item["offset_ns"]
            times = [start + (10 + i * delay) * 1_000_000 for i in tokens]
            requests.append(dict(key=key, status="completed", scheduled_ns=start, submitted_ns=start,
                                 token_ids=tokens, token_ns=times, completed_ns=times[-1],
                                 chunk_sizes=[1] * len(tokens)))
            events.append(dict(key=key, event="arrival"))
            events.extend(dict(key=key, event="token", token=i) for i in tokens)
            events.append(dict(key=key, event="completed"))
        (run / "client.json").write_text(json.dumps(dict(start_ns=0, end_ns=times[-1], requests=requests)))
        (run / "engine.jsonl").write_text("\n".join(map(json.dumps, events)))
        metrics = dict(completed_requests_s=1, output_tokens_s=2, peak_queue_depth=0, peak_gpu_used_bytes=1,
                       completed=2, completed_tokens=5, fragmentation_waits=0, max_submit_lag_ms=0,
                       peak_torch_allocated_bytes=1, peak_reserved_bytes=1)
        (run / "metrics.json").write_text(json.dumps(metrics))
    report(tmp_path)
    stats = json.loads((tmp_path / "summary.json").read_text())["42-5-paged"]
    assert stats["gaps"] == 3 and stats["itl95"] == 3 and stats["gain"] == 25
    assert stats["ttft95"] == 10 and stats["e2e95"] == 16


def test_capacity_latency_counts_individual_requests():
    from scripts.capacity_report import latency
    # 20 gaps, of which exactly one exceeds 50 ms. Nearest-rank p95 is 50 ms.
    times = [750 + i * 50 for i in range(20)] + [2000]
    row = dict(status="completed", submitted_ns=0, token_ns=[t * 10**6 for t in times],
               budget=len(times), chunk_sizes=[1] * len(times))
    assert latency(row) == (750, 50)
    assert latency(dict(row, budget=22)) is None
    assert latency(dict(row, status="rejected")) is None
    row["token_ns"][-2] += 10**6
    assert latency(row) == (750, 51)


def test_prefill_graph_packs_scheduler_tuple():
    model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=1),
                            model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.zeros(1))))
    from engine.paged import PagedModel
    backend = PagedModel(model, BlockPool(2, 2))
    inputs = torch.zeros((1, 5), dtype=torch.long)
    backend.prefill_graphs[3] = (SimpleNamespace(replay=lambda: None), inputs, "logits", None)
    assert backend.forward([SimpleNamespace(key="r", length=0)], [(11, 12, 13)]) == "logits"
    assert inputs.tolist() == [[11, 12, 13, 1, 0]]


def test_capacity_labels_freeze_graph_and_cache_controls():
    from scripts.capacity import configuration

    paged = configuration("pg")
    assert paged["layout"] == "paged" and not paged["static_cohorts"]
    assert paged["graph"] and paged["prefill_graphs"] == [256, 1024, 2048]
    assert configuration("cg") == dict(paged, layout="contiguous")
    assert configuration("f8g") == dict(paged, layout="contiguous", static_cohorts=True)
    assert configuration("pg_384") == dict(paged, pool_blocks=384)
    assert configuration("eager") == dict(paged, graph=False, prefill_graphs=[])


def test_capacity_requires_all_held_out_seeds():
    from collections import defaultdict
    from scripts.capacity_report import aggregate

    trials = [defaultdict(int, mode="final", seed=seed, duration=300, **{"pass": True})
              for seed in (81, 82, 83)]
    assert not aggregate(trials[:2])[0]["validated"]
    assert aggregate(trials)[0]["validated"]
    trials[1]["pass"] = False
    assert not aggregate(trials)[0]["validated"]
