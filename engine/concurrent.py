"""Single-owner FIFO scheduler with batched decode and optional chunked prefill."""
from collections import deque
from dataclasses import dataclass, field
from time import monotonic_ns


@dataclass
class Request:
    key: str
    prompt: tuple
    budget: int
    credits: int
    length: int = 0
    tokens: list = field(default_factory=list)
    state: str = "queued"


class ConcurrentEngine:
    def __init__(self, backend, context_limit, active_cap, eos_ids, record, *, chunk_size=None,
                 static_cohorts=False):
        if min(active_cap, context_limit) < 1 or context_limit > backend.model.config.max_position_embeddings:
            raise ValueError("invalid engine limits")
        if chunk_size is not None and chunk_size < 1:
            raise ValueError("chunk size must be positive")
        self.backend = backend
        self.pool = backend.pool
        self.context_limit = context_limit
        self.active_cap = active_cap
        self.eos_ids = set(eos_ids)
        self.record = record
        self.chunk_size = chunk_size
        self.static_cohorts = static_cohorts
        self.queue = deque()
        self.active = {}
        self.committed = 0

    def event(self, kind, key=None, **fields):
        self.record(dict(event=kind, key=key, time_ns=monotonic_ns(), **fields))

    def submit(self, key, prompt, budget):
        if key in self.active or any(r.key == key for r in self.queue):
            raise ValueError("duplicate live request")
        prompt = tuple(prompt)
        demand = len(prompt) + budget
        r = Request(key, prompt, budget, self.pool.blocks(demand))
        self.event("arrival", key)
        if (not prompt or budget < 1 or demand > self.context_limit or r.credits > self.pool.count
                or any(t < 0 or t >= self.backend.model.config.vocab_size for t in prompt)):
            r.state = "rejected"
            self.event(r.state, key)
        else:
            self.queue.append(r)
        return r

    def finish(self, r, reason):
        if self.active.pop(r.key, None) is not None:
            self.committed -= r.credits
            self.pool.release(r.key)
        r.state = reason
        self.event(reason, r.key)

    def cancel(self, key):
        r = self.active.get(key)
        if r is None:
            r = next((item for item in self.queue if item.key == key), None)
            if r is None:
                return
            self.queue.remove(r)
        self.finish(r, "cancelled")

    def advance(self, rows, inputs, *, emit=True):
        try:
            logits = self.backend.forward(rows, inputs)
            if not emit:
                # Keep prefill complete before returning control to the arrival loop.
                logits[0, 0].item()
                rows[0].length += len(inputs[0])
                return
            tokens = logits.argmax(-1).tolist()
        except Exception:
            for r in rows:
                self.finish(r, "failed")
            raise
        for r, ids, token in zip(rows, inputs, tokens, strict=True):
            r.length += len(ids)
            r.tokens.append(token)
            self.event("token", r.key, token=token)
            if token in self.eos_ids or len(r.tokens) == r.budget:
                self.finish(r, "eos" if token in self.eos_ids else "completed")
            else:
                r.state = "decoding"

    def step(self):
        can_admit = not (self.static_cohorts and self.active)
        while can_admit and self.queue and len(self.active) < self.active_cap:
            r = self.queue[0]
            if self.committed + r.credits > self.pool.count:
                break
            if not self.pool.reserve(r.key, r.credits):
                self.event("fragmentation_wait", r.key, required_blocks=r.credits)
                break
            self.queue.popleft()
            self.active[r.key] = r
            self.committed += r.credits
            r.state = "prefilling"
            self.event("admission", r.key)
        decodes = [r for r in self.active.values() if r.state == "decoding"]
        prompt = next((r for r in self.active.values() if r.state == "prefilling"), None)
        if decodes and self.chunk_size is not None:
            self.advance(decodes, [[r.tokens[-1]] for r in decodes])
        prefill_tokens = 0
        if prompt is not None:
            end = len(prompt.prompt)
            if self.chunk_size is not None:
                end = min(end, prompt.length + self.chunk_size)
            ids = prompt.prompt[prompt.length:end]
            prefill_tokens = len(ids)
            self.advance([prompt], [ids], emit=end == len(prompt.prompt))
        if decodes and self.chunk_size is None:
            self.advance(decodes, [[r.tokens[-1]] for r in decodes])
        self.event("iteration", decode_width=len(decodes), prefill_tokens=prefill_tokens,
                   queue_depth=len(self.queue), free_blocks=len(self.pool.free),
                   live_kv_slots=sum(r.length for r in self.active.values()))
