"""Shared Unix-socket stream and timestamping for the benchmark."""
import asyncio
import json
import math
from time import monotonic_ns


def line(message):
    return json.dumps(message, separators=(",", ":")).encode() + b"\n"


async def serve_stream(reader, writer, generate):
    try:
        request = json.loads(await reader.readline())
        async for message in generate(request):
            writer.write(line(message))
            await writer.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass
    except Exception as exc:
        writer.write(line({"status": "error", "detail": repr(exc)}))
        await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()


async def replay(socket, trace):
    start = monotonic_ns()

    async def request(item):
        scheduled = start + item["offset_ns"]
        await asyncio.sleep(max(0, (scheduled - monotonic_ns()) / 1e9))
        reader, writer = await asyncio.open_unix_connection(socket)
        request_bytes = line(item)
        submitted = monotonic_ns()
        tokens, times, chunks = [], [], []
        try:
            writer.write(request_bytes)
            await writer.drain()
            while data := await reader.readline():
                received = monotonic_ns()
                message = json.loads(data)
                if "status" in message:
                    return dict(key=item["key"], kind=item["kind"], budget=item["budget"],
                                scheduled_ns=scheduled, submitted_ns=submitted, completed_ns=received,
                                token_ids=tokens, token_ns=times, chunk_sizes=chunks, **message)
                chunk = message["tokens"]
                tokens.extend(chunk)
                times.extend([received] * len(chunk))
                chunks.append(len(chunk))
            raise RuntimeError(f"stream closed without a terminal event: {item['key']}")
        finally:
            writer.close()
            await writer.wait_closed()

    requests = await asyncio.gather(*(request(item) for item in trace))
    for item in requests:
        if item["status"] == "completed" and len(item["token_ids"]) == item["budget"]:
            continue
        if item["status"] != "rejected":
            raise RuntimeError(f"unexpected stream outcome: {item['key']} {item['status']} {item.get('detail')}")
    return dict(start_ns=start, end_ns=max(r["completed_ns"] for r in requests), requests=requests)


async def control(socket, operation, **kwargs):
    reader, writer = await asyncio.open_unix_connection(socket, limit=512 * 1024**2)
    try:
        writer.write(line(dict(operation=operation, **kwargs)))
        await writer.drain()
        result = json.loads(await reader.readline())
        if result.get("status") == "error":
            raise RuntimeError(result["detail"])
        return result
    finally:
        writer.close()
        await writer.wait_closed()


def percentile95(values):
    return sorted(values)[math.ceil(len(values) * .95) - 1] if values else None


def summarize(data):
    """Nearest-rank p95 over pooled gaps and over one TTFT per long request."""
    requests = data["requests"]
    completed = [r for r in requests if r["status"] == "completed"]
    gaps = [(b - a) / 1e6 for r in completed if r["kind"] == "short"
            for a, b in zip(r["token_ns"], r["token_ns"][1:])]
    long_ttft = [(r["token_ns"][0] - r["scheduled_ns"]) / 1e6
                 for r in completed if r["kind"] == "long"]
    elapsed = (data["end_ns"] - data["start_ns"]) / 1e9
    tokens = sum(len(r["token_ids"]) for r in completed)
    return dict(elapsed_s=elapsed, offered=len(requests), completed=len(completed), completed_tokens=tokens,
                output_tokens_s=tokens / elapsed, offered_requests_s=len(requests) / elapsed,
                completed_requests_s=len(completed) / elapsed,
                rejection_fraction=sum(r["status"] == "rejected" for r in requests) / len(requests),
                short_gap_count=len(gaps), long_ttft_count=len(long_ttft), short_gap_p95_ms=percentile95(gaps),
                long_ttft_p95_ms=percentile95(long_ttft),
                multi_token_chunks=sum(n > 1 for r in requests for n in r["chunk_sizes"]))
