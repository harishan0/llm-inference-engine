"""Run the Stage 1 parity suite or 4B capacity probe on one assigned GPU."""
import json
import math
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.contiguous import ContiguousRequest, generate


@torch.inference_mode()
def check_prompt(model, ids, forced, reference_file, tolerance=None):
    request = ContiguousRequest(model, ids.size(1) + len(forced))
    prefix = ids
    inputs = ids
    observed = 0.0
    refs = []
    hf_cache = None
    for step in range(len(forced) + 1):
        cached = request.forward(inputs).float()
        full = ContiguousRequest(model, prefix.size(1)).forward(prefix).float()
        hf = model(prefix, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        cached_hf = model(inputs, past_key_values=hf_cache, use_cache=True, logits_to_keep=1)
        hf_cache = cached_hf.past_key_values
        hf_next = cached_hf.logits[:, -1].float()
        print("HF cached/full drift", (hf_next - hf).abs().max().item(),
              "custom/HF cached drift", (cached - hf_next).abs().max().item())
        refs.append(hf.cpu())
        errors = [(cached - ref).abs().max().item() for ref in (full, hf)]
        # HF independently measures the BF16 drift caused by changing forward shape.
        hf_drift = (hf_next - hf).abs()
        excess = max(((cached - ref).abs() - hf_drift).max().item() for ref in (full, hf))
        observed = max(observed, (cached - hf_next).abs().max().item(), excess)
        print("forced", prefix.tolist(), "max_abs_custom_hf", errors, "excess", excess)
        if tolerance is not None:
            assert excess <= tolerance
            torch.testing.assert_close(cached, hf_next, atol=tolerance, rtol=0)
        if step < len(forced):
            inputs = ids.new_tensor([[forced[step]]])
            prefix = torch.cat([prefix, inputs], dim=1)
    torch.save(torch.cat(refs), reference_file)
    return observed


@torch.inference_mode()
def parity(model, tokenizer, directory):
    forced = [11, 100, 42]
    def run(text, idx, tolerance=None):
        ids = tokenizer(text, return_tensors="pt").input_ids.cuda()
        drift = check_prompt(model, ids, forced, directory / f"{idx}.pt", tolerance)
        if tolerance is None:
            return drift
        expected = []
        prefix = ids
        eos = model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        for _ in range(5):
            logits = model(prefix, use_cache=False, logits_to_keep=1).logits[:, -1]
            top = logits.float().topk(2)
            token = top.indices[0, 0].item()
            print("HF top two", top.indices.tolist(), top.values.tolist())
            expected.append(token)
            if token in eos:
                break
            prefix = torch.cat([prefix, ids.new_tensor([[token]])], dim=1)
        actual = generate(model, ids, 5, eos)
        print("greedy", actual, "HF", expected)
        assert actual == expected
        assert generate(model, ids, 1, set()) == expected[:1]
        assert generate(model, ids, 5, {expected[0]}) == expected[:1]

    drift = max(run("Hello", "dev1"), run("The capital of Italy is", "dev2"))
    # Round twice the observed maximum to a power of two before held-out evaluation.
    atol = 2 ** math.ceil(math.log2(max(2 * drift, torch.finfo(torch.bfloat16).eps)))
    print("calibration max", drift, "frozen atol", atol, "rtol", 0)
    run("Hi", "test1", atol)
    run("The capital of France is", "test2", atol)
    run("Water freezes at", "test3", atol)


@torch.inference_mode()
def profile(model):
    free, total = torch.cuda.mem_get_info()
    print("after load free/total", free, total)
    for length in (32, 2048):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        request = ContiguousRequest(model, length + 2)
        ids = torch.arange(length, device="cuda")[None]
        logits = request.forward(ids)
        torch.cuda.synchronize()
        print("prompt", length, "KV bytes", request.kv.nbytes, "prefill peak allocated/reserved",
              torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
        torch.cuda.reset_peak_memory_stats()
        request.forward(logits.argmax(-1, keepdim=True))
        torch.cuda.synchronize()
        free_now, _ = torch.cuda.mem_get_info()
        block_bytes = request.kv.nbytes // (length + 2) * 16
        print("decode peak allocated/reserved", torch.cuda.max_memory_allocated(),
              torch.cuda.max_memory_reserved(), "block bytes", block_bytes,
              "additional blocks from free bytes at current reservation", free_now // block_bytes)
        del request, ids, logits


if __name__ == "__main__":
    size, output = sys.argv[1:]
    repo = f"Qwen/Qwen3-{size}"
    rev = {"1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
           "4B": "1cfa9a7208912126459214e8b04321603b3df60c"}[size]
    torch.manual_seed(42)
    print(repo, rev, "seed 42", torch.cuda.get_device_name(), "free/total", torch.cuda.mem_get_info())
    index = hf_hub_download(repo, "model.safetensors.index.json", revision=rev, local_files_only=True)
    weight_bytes = json.loads(Path(index).read_text())["metadata"]["total_size"]
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < weight_bytes:
        sys.exit(f"Insufficient GPU memory: {free_bytes} free bytes for {weight_bytes} weight bytes")
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda")
    if size == "1.7B":
        parity(model, tokenizer, Path(output))
    else:
        profile(model)
