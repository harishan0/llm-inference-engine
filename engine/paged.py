"""Block allocation and gathered attention for full-attention Qwen3."""
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class BlockPool:
    def __init__(self, count, block_size):
        if min(count, block_size) < 1:
            raise ValueError("block dimensions must be positive")
        self.count = count
        self.block_size = block_size
        self.free = list(range(count))
        self.tables = {}

    def blocks(self, tokens):
        return (tokens + self.block_size - 1) // self.block_size

    def reserve(self, key, count):
        return True

    def read(self, cache, indices, offsets):
        return cache[indices, offsets]

    def extend(self, key, length):
        table = self.tables.get(key, [])
        needed = self.blocks(length) - len(table)
        if needed < 0 or needed > len(self.free):
            raise ValueError("invalid block extension")
        table.extend(self.free.pop() for _ in range(needed))
        self.tables[key] = table
        return table

    def release(self, key):
        self.free.extend(self.tables.pop(key, []))


class ContiguousPool(BlockPool):
    """Reserve the full declared capacity in one first-fit, block-aligned span."""

    def reserve(self, key, count):
        run = []
        for block in sorted(self.free):
            if run and block != run[-1] + 1:
                run.clear()
            run.append(block)
            if len(run) == count:
                self.tables[key] = run
                reserved = set(run)
                self.free = [b for b in self.free if b not in reserved]
                return True
        return False

    def extend(self, key, length):
        table = self.tables[key]
        if self.blocks(length) > len(table):
            raise ValueError("contiguous capacity exceeded")
        return table[:self.blocks(length)]


class PagedModel:
    def __init__(self, model, pool):
        self.model = model
        self.pool = pool
        cfg = model.config
        self.kv = model.model.embed_tokens.weight.new_empty((
            cfg.num_hidden_layers, 2, pool.count, pool.block_size, cfg.num_key_value_heads, cfg.head_dim
        ))

    @torch.inference_mode()
    def forward(self, requests, ids):
        """Append equal-width inputs at each row's current length."""
        device = self.kv.device
        tokens = torch.tensor(ids, device=device)
        batch, width = tokens.shape
        starts = [r.length for r in requests]
        ends = [s + width for s in starts]
        tables = [self.pool.extend(r.key, end) for r, end in zip(requests, ends, strict=True)]
        longest = max(ends)
        table_width = self.pool.blocks(longest)
        table = torch.tensor([t + [t[-1]] * (table_width - len(t)) for t in tables], device=device)
        pos = torch.tensor(starts, device=device)[:, None] + torch.arange(width, device=device)
        size = self.pool.block_size
        dst = table.gather(1, pos // size)
        history = torch.arange(longest, device=device)[None]
        lengths = torch.tensor(ends, device=device)[:, None]
        valid = history < lengths
        if width == 1:
            mask = valid[:, None, None, :]
        elif any(starts):
            mask = (valid[:, None, :] & (history[:, None, :] <= pos[:, :, None]))[:, None]
        else:
            mask = None
        src_pos = history.minimum(lengths - 1)
        src = table.gather(1, src_pos // size)
        offsets = src_pos % size
        core = self.model.model
        hidden = core.embed_tokens(tokens)
        cos, sin = core.rotary_emb(hidden, pos)
        for layer, (keys, values) in zip(core.layers, self.kv, strict=True):
            x = layer.input_layernorm(hidden)
            attn = layer.self_attn
            shape = (batch, width, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            keys[dst, pos % size] = k.transpose(1, 2)
            values[dst, pos % size] = attn.v_proj(x).view(shape)
            k = self.pool.read(keys, src, offsets).transpose(1, 2)
            v = self.pool.read(values, src, offsets).transpose(1, 2)
            attended = scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None,
                enable_gqa=True, scale=attn.scaling,
            )
            hidden = hidden + attn.o_proj(attended.transpose(1, 2).reshape(batch, width, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return self.model.lm_head(core.norm(hidden[:, -1]))
