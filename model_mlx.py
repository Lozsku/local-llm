"""
The GPT in MLX, shared by train_mlx.py (training) and generate.py (writing text).

Every architecture choice from checkpoint 6 is a field of Config; the defaults are the v2 model.
The model takes an optional KV cache: the keys and values of the tokens it has already seen, so that writing one more
token only runs that one token through the network instead of the whole story again.
"""
from dataclasses import dataclass, fields
import mlx.core as mx
import mlx.nn as nn


@dataclass
class Config:
    vocab_size: int = 4096
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    n_kv_head: int = 0          # 0 = same as n_head, fewer = GQA, 1 = MQA
    dropout: float = 0.0
    pos_enc: str = 'rope'       # 'learned', 'rope', 'alibi' or 'none'
    norm: str = 'rmsnorm'       # or 'layernorm'
    norm_first: bool = True     # pre-norm (GPT-2 and later) or post-norm (original Transformer)
    mlp: str = 'swiglu'         # or 'gelu'
    bias: bool = False
    tie_embeddings: bool = True
    qk_norm: bool = True

    def __post_init__(self):
        self.n_kv_head = self.n_kv_head or self.n_head
        assert self.pos_enc in ('learned', 'rope', 'alibi', 'none') and self.norm in ('layernorm', 'rmsnorm')
        assert self.mlp in ('gelu', 'swiglu') and self.n_embd % self.n_head == 0 and self.n_head % self.n_kv_head == 0

    @classmethod
    def from_settings(cls, settings, **overrides):
        """Build from a run's settings.json (or train_mlx.py's settings), ignoring the training-only ones."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in {**settings, **overrides}.items() if k in names})


def make_norm(c, dims):
    return nn.RMSNorm(dims) if c.norm == 'rmsnorm' else nn.LayerNorm(dims, bias=c.bias)


def attention_mask(c, T, offset):
    """What T new queries (at positions offset..offset+T-1) may see of the offset+T keys: the past only."""
    if c.pos_enc != 'alibi' and T == 1:
        return None                                       # one new token may look at everything before it
    if c.pos_enc != 'alibi' and offset == 0:
        return 'causal'
    dist = mx.arange(offset, offset + T)[:, None] - mx.arange(offset + T)[None, :]  # how far back each key is
    if c.pos_enc == 'alibi':  # ALiBi: no position vectors; each head subtracts slope * distance from its scores
        slopes = mx.array([2 ** (-8 * (h + 1) / c.n_head) for h in range(c.n_head)])
        return mx.where(dist >= 0, -slopes[:, None, None] * dist, -mx.inf)
    return mx.where(dist >= 0, 0.0, -mx.inf)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, hs = c, c.n_embd // c.n_head
        self.qkv = nn.Linear(c.n_embd, (c.n_head + 2 * c.n_kv_head) * hs, bias=c.bias)
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=c.bias)
        if c.qk_norm:
            self.q_ln, self.k_ln = nn.RMSNorm(hs), nn.RMSNorm(hs)
        if c.pos_enc == 'rope':
            self.rope = nn.RoPE(hs)

    def __call__(self, x, cache=None):
        c, (B, T, C) = self.c, x.shape
        hs = C // c.n_head
        q, k, v = mx.split(self.qkv(x), [c.n_head * hs, (c.n_head + c.n_kv_head) * hs], axis=-1)
        q = q.reshape(B, T, c.n_head, hs).transpose(0, 2, 1, 3)
        k, v = [a.reshape(B, T, c.n_kv_head, hs).transpose(0, 2, 1, 3) for a in (k, v)]
        offset = 0 if cache is None else cache[0].shape[2]  # how many tokens came before these
        if c.qk_norm:
            q, k = self.q_ln(q), self.k_ln(k)
        if c.pos_enc == 'rope':
            q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
        if cache is not None:
            k, v = mx.concatenate([cache[0], k], axis=2), mx.concatenate([cache[1], v], axis=2)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=hs ** -0.5, mask=attention_mask(c, T, offset))
        return self.proj(y.transpose(0, 2, 1, 3).reshape(B, T, C)), (k, v)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.ln1, self.ln2 = make_norm(c, c.n_embd), make_norm(c, c.n_embd)
        self.attn = Attention(c)
        # SwiGLU has 3 matrices, so 8/3 * n_embd keeps the size; rounded up to a multiple of 8 (341 ran 20% slower)
        hidden = (int(8 * c.n_embd / 3) + 7) // 8 * 8 if c.mlp == 'swiglu' else 4 * c.n_embd
        self.fc = nn.Linear(c.n_embd, 2 * hidden if c.mlp == 'swiglu' else hidden, bias=c.bias)
        self.fc_proj = nn.Linear(hidden, c.n_embd, bias=c.bias)
        self.drop = nn.Dropout(c.dropout)

    def ff(self, x):
        h = self.fc(x)
        if self.c.mlp == 'swiglu':
            gate, h = mx.split(h, 2, axis=-1)
            h = nn.silu(gate) * h
        else:
            h = nn.gelu(h)
        return self.drop(self.fc_proj(h))

    def __call__(self, x, cache=None):
        if self.c.norm_first:
            a, kv = self.attn(self.ln1(x), cache)
            x = x + a
            return x + self.ff(self.ln2(x)), kv
        a, kv = self.attn(x, cache)
        x = self.ln1(x + a)
        return self.ln2(x + self.ff(x)), kv


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.n_embd)
        if c.pos_enc == 'learned':
            self.pos_emb = nn.Embedding(c.block_size, c.n_embd)
        self.blocks = [Block(c) for _ in range(c.n_layer)]
        self.ln_f = make_norm(c, c.n_embd)
        if not c.tie_embeddings:
            self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)

    def __call__(self, idx, cache=None):
        """Logits for every position, and the new cache (one (keys, values) pair per layer)."""
        offset = 0 if cache is None else cache[0][0].shape[2]
        x = self.tok_emb(idx)
        if self.c.pos_enc == 'learned':
            assert offset + idx.shape[1] <= self.c.block_size, 'learned positions stop at block_size'
            x = x + self.pos_emb(mx.arange(offset, offset + idx.shape[1]))
        new_cache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if cache is None else cache[i])
            new_cache.append(kv)
        x = self.ln_f(x)
        return (self.tok_emb.as_linear(x) if self.c.tie_embeddings else self.lm_head(x)), new_cache
