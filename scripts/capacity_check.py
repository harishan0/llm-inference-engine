"""Check layout parity and isolate BF16 batch-width effects with teacher forcing."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM

from engine.contiguous import ContiguousRequest
from engine.paged import BlockPool, ContiguousPool, PagedModel
from scripts.stage3 import REVISION


@torch.inference_mode()
def check(folder):
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-4B", revision=REVISION, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
    if (folder / "engine.jsonl").exists():
        from engine.concurrent import ConcurrentEngine
        cfg = json.loads((folder / "manifest.json").read_text())
        trace = json.loads((folder.parent / f"{cfg['trace_seed']}-{cfg['rate']}.json").read_text())
        prompts = {folder.name + "/" + r["key"]: r for r in trace}
        pool = ContiguousPool(cfg["blocks"], 16)
        backend = PagedModel(model, pool)
        backend.capture_decode(cfg["cap"], cfg["context_limit"])
        events = []
        engine = ConcurrentEngine(backend, cfg["context_limit"], cfg["cap"], [], events.append)
        expected = []
        for line in (folder / "engine.jsonl").read_text().splitlines():
            event = json.loads(line)
            if event["event"] == "arrival":
                item = prompts[event["key"]]
                engine.submit(event["key"], item["token_ids"], item["budget"])
            elif event["event"] == "iteration":
                engine.step()
            elif event["event"] == "token":
                expected.append((event["key"], event["token"]))
        actual = [(e["key"], e["token"]) for e in events if e["event"] == "token"]
        assert actual == expected
        print("Identical token IDs with contiguous allocation and eager prefill", len(actual))
        return
    trace = json.loads((folder/"70-2.0.json").read_text())
    client = json.loads((folder/"70-2.0-f8/client.json").read_text())
    for item, result in zip(trace, client["requests"], strict=True):
        ids = [item["token_ids"]] + [[t] for t in result["token_ids"][:-1]]
        ref = ContiguousRequest(model, 2304)
        scores = torch.cat([ref.forward(torch.tensor([tokens], device="cuda")) for tokens in ids])
        print("reference", item["budget"], "same-token count",
              sum(a == b for a,b in zip(scores.argmax(-1).tolist(),result["token_ids"])))
        for width in (1, 2):
            outputs = []
            for pool_type in (ContiguousPool, BlockPool):
                pool = pool_type(288, 16)
                backend = PagedModel(model, pool)
                backend.capture_decode(width, 2304)
                if pool_type is BlockPool:
                    backend.capture_prefill([len(ids[0])])
                rows = [SimpleNamespace(length=0, key=str(i)) for i in range(width)]
                for row in rows:
                    assert pool.reserve(row.key, 144)
                    backend.forward([row], [ids[0]])
                    row.length = len(ids[0])
                logits = []
                for tokens in ids[1:]:
                    logits.append(backend.forward(rows, [tokens]*width)[0].clone())
                    for row in rows:
                        row.length += 1
                outputs.append(torch.stack(logits))
                del backend
            assert torch.equal(*outputs)
            out = outputs[0]
            print("exact layout parity",width,len(out),"reference mean abs error",
                  (out.float()-scores[1:].float()).abs().mean().item(),
                  "argmax changes", (out.argmax(-1)!=scores[1:].argmax(-1)).sum().item(),
                  "token 10", out[8].topk(3), "reference",scores[9].topk(3))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
