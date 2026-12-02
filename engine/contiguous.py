"""Single-request BF16 inference for full-attention Qwen3 checkpoints."""
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class ContiguousRequest:
    def __init__(self, model, capacity):
        self.model = model
        cfg = model.config
        if not 1 <= capacity <= cfg.max_position_embeddings:
            raise ValueError("capacity exceeds model limits or is empty")
        self.kv = model.model.embed_tokens.weight.new_empty(
            (cfg.num_hidden_layers, 2, 1, cfg.num_key_value_heads, capacity, cfg.head_dim)
        )
        self.length = 0

    @torch.inference_mode()
    def forward(self, ids):
        """Prefill a single prompt or append one decode token. Return next-token logits."""
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("expected one nonempty sequence")
        count = ids.shape[1]
        start = self.length
        end = start + count
        if end > self.kv.size(-2) or (start and count != 1):
            raise ValueError("invalid append length for this request")
        core = self.model.model
        hidden = core.embed_tokens(ids)
        positions = torch.arange(start, end, device=ids.device)[None]
        cos, sin = core.rotary_emb(hidden, positions)
        for layer, (keys, values) in zip(core.layers, self.kv, strict=True):
            x = layer.input_layernorm(hidden)
            attn = layer.self_attn
            shape = (1, count, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            v = attn.v_proj(x).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            keys[:, :, start:end] = k
            values[:, :, start:end] = v
            # One-token decode attends to every valid key, including its own.
            attended = scaled_dot_product_attention(
                q, keys[:, :, :end], values[:, :, :end], is_causal=count > 1,
                enable_gqa=True, scale=attn.scaling,
            )
            hidden = hidden + attn.o_proj(attended.transpose(1, 2).reshape(1, count, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        self.length = end
        return self.model.lm_head(core.norm(hidden[:, -1]))


@torch.inference_mode()
def generate(model, prompt, max_new_tokens, eos_ids):
    """Return emitted token IDs, including a terminating EOS."""
    if max_new_tokens < 0:
        raise ValueError("negative output budget")
    if max_new_tokens == 0:
        return []
    request = ContiguousRequest(model, prompt.size(1) + max_new_tokens)
    emitted = []
    ids = prompt
    for _ in range(max_new_tokens):
        ids = request.forward(ids).argmax(-1, keepdim=True)
        token = ids.item()
        emitted.append(token)
        if token in eos_ids:
            break
    return emitted
