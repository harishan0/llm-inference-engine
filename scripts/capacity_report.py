"""Per-request streaming targets and capacity curves for Stage 4 traces."""
import json
import math
from bisect import bisect_right
from collections import defaultdict
from statistics import mean, median

from scripts.benchmark_client import percentile95


def read(path):
    return json.loads(path.read_text())


def latency(r):
    times = r["token_ns"]
    if r["status"] != "completed" or len(times) != r["budget"]:
        return None
    assert all(c == 1 for c in r["chunk_sizes"])
    return (times[0]-r["submitted_ns"])/1e6, percentile95([(b-a)/1e6 for a,b in zip(times,times[1:])])


def analyze(folder):
    data = read(folder/"client.json")
    cfg = read(folder/"manifest.json")
    metrics = read(folder/"metrics.json")
    events = [json.loads(line) for line in (folder/"engine.jsonl").read_text().splitlines()]
    all_rows = data["requests"]
    rows = all_rows[cfg["lead"]:]
    assert len(rows) == cfg["count"]
    arrivals = [e["key"] for e in events if e["event"] == "arrival"]
    assert sorted(arrivals) == sorted(r["key"] for r in all_rows)
    trace = read(folder.parent / f"{cfg['trace_seed']}-{cfg['rate']}.json")
    for r, item in zip(all_rows, trace, strict=True):
        assert r["scheduled_ns"] == data["start_ns"] + item["offset_ns"]
        assert r["key"] == folder.name + "/" + item["key"]
        assert r["budget"] == item["budget"]
    sent = defaultdict(list)
    receipt_lag = []
    emitted = {}
    admitted = {}
    for e in events:
        if e["event"] == "token":
            sent[e["key"]].append(e["time_ns"])
            emitted.setdefault(e["key"], []).append(e["token"])
        if e["event"] == "admission":
            admitted[e["key"]] = e["time_ns"]
    times = []
    outcomes = []
    good = tokens = 0
    for r in rows:
        assert emitted.get(r["key"], []) == r["token_ids"]
        receipt_lag.extend((b - a) / 1e6 for a, b in zip(sent[r["key"]], r["token_ns"], strict=True))
        pair = latency(r)
        outcomes.append(dict(key=r["key"], ttft=pair[0] if pair else None,
                             itl95=pair[1] if pair else None, tokens=len(r["token_ids"]),
                             passed=bool(pair and pair[0] <= 750 and pair[1] <= 50)))
        if pair:
            times.append(pair)
            tokens += len(r["token_ids"])
            good += pair[0] <= 750 and pair[1] <= 50
    (folder/"outcomes.json").write_text(json.dumps(outcomes))
    n = len(rows)
    rate = cfg["rate"]
    duration = n/rate
    start = rows[0]["scheduled_ns"]
    stop = start + round(duration*1e9)
    steps = [e for e in events if e["event"] == "iteration"]
    stamps = [e["time_ns"] for e in steps]
    timeline = []
    for second in range(1, math.ceil(duration)+1):
        t = min(start+second*10**9, stop)
        j = bisect_right(stamps, t)-1
        timeline.append(dict(seconds=(t-start)/1e9,
                             arrivals=sum(start <= r["submitted_ns"] < t for r in all_rows),
                             completions=sum(start <= r["completed_ns"] < t for r in all_rows),
                             outstanding=sum(r["submitted_ns"] < t <= r["completed_ns"] for r in all_rows),
                             queue=steps[j]["queue_depth"] if j >= 0 else 0))
    (folder/"timeline.json").write_text(json.dumps(timeline))
    q = [s["queue"] for s in timeline]
    growth = mean(q[len(q)//2:])-mean(q[:max(1,len(q)//2)])
    pace = timeline[-1]["completions"]/duration
    delivered = (n-1)*1e9/(rows[-1]["submitted_ns"]-rows[0]["submitted_ns"])
    ttft = [t for t,i in times]
    itl = [i for t,i in times]
    streamed = sum(start <= t < stop for r in all_rows for t in r["token_ns"])
    result = dict(name=folder.name, mode=cfg["mode"], seed=cfg["trace_seed"], variant=cfg["label"],
                  receipt_lag95=percentile95(receipt_lag), receipt_lag_max=max(receipt_lag, default=None),
                  rejected=sum(r["status"] == "rejected" for r in rows),
                  timeouts=sum(r["status"] == "timeout" for r in rows), job=cfg["job"], n=n, duration=duration, rate=rate,
                  delivered=delivered, completions_s=pace, tokens=tokens, tokens_s=streamed/duration,
                  drain_s=max(0,(data["end_ns"]-stop)/1e9), failures=n-len(times), good=good,
                  joint=good/n, ttft50=median(ttft), ttft95=percentile95(ttft),
                  itl50=median(itl), itl95=percentile95(itl),
                  late_ttft=sum(t>750 for t in ttft), late_itl=sum(i>50 for i in itl),
                  queue_peak=max(e["queue_depth"] for e in steps if start <= e["time_ns"] < stop), queue_growth=growth,
                  admission95=percentile95([(admitted[r["key"]]-r["submitted_ns"])/1e6
                                           for r in rows if r["key"] in admitted]),
                  vram=metrics["peak_gpu_used_bytes"]/2**30,
                  reserved=metrics["peak_reserved_bytes"]/2**30,
                  kv_pool=cfg["cache_bytes"]/2**30,
                  kv_live=metrics["peak_live_kv_slots"]*cfg["cache_bytes"]/cfg["blocks"]/16/2**30,
                  blocks_used=max(cfg["blocks"]-e["free_blocks"] for e in steps),
                  fragmentation=metrics["fragmentation_waits"],
                  lag=metrics["max_submit_lag_ms"])
    for kind, mixed in (("decode",False), ("mixed",True)):
        d = [(b["time_ns"]-a["time_ns"])/1e6 for a,b in zip(steps,steps[1:])
             if start <= b["time_ns"] < stop and b["decode_width"] and bool(b["prefill_tokens"]) == mixed]
        result[kind+"_ms"] = median(d) if d else None
    result["width"] = mean(e["decode_width"] for e in steps if e["decode_width"])
    result["pass"] = (good/n >= .95 and result["failures"]/n < .01 and growth <= 1
                      and (cfg["mode"] not in ("final", "pressure") or pace >= .95*rate)
                      and abs(delivered/rate-1) < .01 and result["vram"] <= 16 and result["reserved"] <= 14)
    (folder/"capacity.json").write_text(json.dumps(result,indent=2))
    print("CAP",json.dumps(result),flush=True)
    return result


def aggregate(curve):
    """Require a complete held-out seed set before declaring a passing load."""
    groups = defaultdict(list)
    for row in curve:
        if row["mode"] == "final":
            groups[row["rate"], row["variant"]].append(row)
    summary = []
    for (rate, variant), trials in sorted(groups.items()):
        trials.sort(key=lambda r: r["seed"])
        complete = [r["seed"] for r in trials] == [81, 82, 83]
        summary.append(dict(
            rate=rate, variant=variant, jobs=[r["job"] for r in trials],
            validated=complete and all(r["pass"] and r["duration"] >= 300 for r in trials),
            attainment=[r["joint"] for r in trials],
            means={k: mean(r[k] for r in trials) for k in (
                "delivered", "completions_s", "tokens_s", "ttft50", "ttft95", "itl50", "itl95",
                "joint", "admission95", "width")},
            maxima={k: max(r[k] for r in trials) for k in (
                "queue_peak", "queue_growth", "drain_s", "lag", "receipt_lag95", "receipt_lag_max",
                "vram", "reserved", "kv_live")},
            totals={k: sum(r[k] for r in trials) for k in (
                "n", "good", "tokens", "failures", "rejected", "timeouts", "late_ttft", "late_itl")},
        ))
    return summary


if __name__ == "__main__":
    import sys
    from pathlib import Path
    curve = [analyze(p.parent) for job in sys.argv[1:] for p in sorted(Path(job).glob("*/metrics.json"))]
    Path("results/capacity/curve.json").write_text(json.dumps(curve,indent=2))
    Path("results/capacity/summary.json").write_text(json.dumps(aggregate(curve), indent=2))
