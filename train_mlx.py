"""
The same GPT and the same training as model.py + train.py, written in Apple's MLX instead of PyTorch.
It takes the same settings and writes the same log.csv, so runs from both can be plotted together.
Since checkpoint 5 this is the main training script (MLX was 1.7x faster); train.py stays as the PyTorch reference.

    uv run train_mlx.py config/tinystories.py --out_dir=experiments/mlx

Differences from PyTorch worth knowing:
- MLX is lazy: nothing is computed until a value is needed (mx.eval). The whole step is built first, then run.
- mx.compile turns the whole training step into one fused GPU program.
- No dropout inside attention (MLX's fast attention doesn't have it), so compare at dropout=0.
"""
import os
import sys
import json
import math
import time
from ast import literal_eval
from functools import partial
import numpy as np
import torch  # only to make the same random eval windows as train.py
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map_with_path, tree_flatten
from bpe import Tokenizer

# -----------------------------------------------------------------------------
# settings (the same names as train.py)
out_dir = 'experiments/mlx'
dataset = 'shakespeare'
seed = 1337
block_size = 128
n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.0
batch_size = 32
max_iters = 2000
learning_rate = 6e-3     # checkpoint 5 recipe: lr 6e-3, WSD, Muon, no weight decay (was 1e-3, cosine, AdamW, 0.1)
min_lr = 6e-4
warmup_iters = 100
schedule = 'wsd'       # 'cosine', 'constant', or 'wsd' (warmup, stable, then straight down over the last 20%)
optimizer_name = 'muon'   # 'adamw', 'lion', or 'muon' (Muon for the matrices inside the blocks, AdamW for the rest)
muon_lr = 0.02         # Muon's own learning rate
weight_decay = 0.0
grad_clip = 1.0        # 0 = no clipping
scaled_init = False    # GPT-2: layers that write into the residual start smaller, std 0.02 / sqrt(2 * n_layer)
eval_interval = 250
eval_iters = 50
start = '\n'
dtype = 'float32'      # or 'bfloat16': the whole model in 16 bits
compile = True         # mx.compile the training step
final_exam = True      # bits per byte on the whole val set at the end
# architecture: the checkpoint 6 "v2" model (0.701 bpb). The GPT-2 baseline (0.721) was:
# --pos_enc=learned --norm=layernorm --mlp=gelu --bias=True --tie_embeddings=False --qk_norm=False
pos_enc = 'rope'       # 'learned' table, 'rope' (rotate q and k), 'alibi' (distance penalty), or 'none'
norm = 'rmsnorm'       # or 'layernorm' (subtract the mean, scale and shift)
norm_first = True      # True: norm before each sublayer (GPT-2). False: after the residual add (original Transformer)
mlp = 'swiglu'         # or 'gelu'. swiglu: gated, hidden 8/3 * n_embd so the parameter count stays the same
bias = False           # biases in every Linear and LayerNorm
tie_embeddings = True  # the output head reuses the token embedding table (28% fewer parameters, same quality)
n_kv_head = 0          # heads for keys and values: 0 = same as n_head, fewer = GQA, 1 = MQA
qk_norm = True         # RMSNorm on queries and keys
# -----------------------------------------------------------------------------
setting_names = [k for k, v in globals().items() if isinstance(v, (int, float, str)) and not k.startswith('_')]
for arg in sys.argv[1:]:
    if arg.startswith('--'):
        key, val = arg[2:].split('=', 1)
        assert key in globals(), f"unknown setting: {key}"
        try:
            globals()[key] = literal_eval(val)
        except (ValueError, SyntaxError):
            globals()[key] = val
    else:
        exec(open(arg).read())
settings = {k: globals()[k] for k in setting_names if k in globals()}
assert optimizer_name in ('adamw', 'lion', 'muon') and schedule in ('cosine', 'constant', 'wsd')
assert pos_enc in ('learned', 'rope', 'alibi', 'none') and norm in ('layernorm', 'rmsnorm') and mlp in ('gelu', 'swiglu')
n_kv_head = n_kv_head or n_head
assert n_embd % n_head == 0 and n_head % n_kv_head == 0
head_size = n_embd // n_head
# -----------------------------------------------------------------------------


def Norm(dims=n_embd):
    return nn.RMSNorm(dims) if norm == 'rmsnorm' else nn.LayerNorm(dims, bias=bias)


def alibi_mask():
    """ALiBi: no position vectors; each head subtracts slope * distance from its attention scores."""
    slopes = mx.array([2 ** (-8 * (h + 1) / n_head) for h in range(n_head)])
    dist = mx.arange(block_size)[:, None] - mx.arange(block_size)[None, :]  # how far back each key is
    return mx.where(dist >= 0, -slopes[:, None, None] * dist, -mx.inf)     # -inf: no looking ahead


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(n_embd, (n_head + 2 * n_kv_head) * head_size, bias=bias)
        self.proj = nn.Linear(n_embd, n_embd, bias=bias)
        if qk_norm:
            self.q_ln, self.k_ln = nn.RMSNorm(head_size), nn.RMSNorm(head_size)
        if pos_enc == 'rope':
            self.rope = nn.RoPE(head_size)
        if pos_enc == 'alibi':
            self._alibi = alibi_mask()  # starts with _ so it isn't a parameter

    def __call__(self, x):
        B, T, C = x.shape
        q, k, v = mx.split(self.qkv(x), [n_head * head_size, (n_head + n_kv_head) * head_size], axis=-1)
        q = q.reshape(B, T, n_head, head_size).transpose(0, 2, 1, 3)
        k, v = [a.reshape(B, T, n_kv_head, head_size).transpose(0, 2, 1, 3) for a in (k, v)]
        if qk_norm:
            q, k = self.q_ln(q), self.k_ln(k)
        if pos_enc == 'rope':
            q, k = self.rope(q), self.rope(k)
        mask = self._alibi[:, :T, :T] if pos_enc == 'alibi' else 'causal'
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_size ** -0.5, mask=mask)  # GQA built in
        return self.proj(y.transpose(0, 2, 1, 3).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = Norm(), Norm()
        self.attn = Attention()
        # SwiGLU has 3 matrices, so 8/3 * n_embd keeps the size; rounded up to a multiple of 8 (341 ran 20% slower)
        hidden = (int(8 * n_embd / 3) + 7) // 8 * 8 if mlp == 'swiglu' else 4 * n_embd
        self.fc = nn.Linear(n_embd, 2 * hidden if mlp == 'swiglu' else hidden, bias=bias)
        self.fc_proj = nn.Linear(hidden, n_embd, bias=bias)
        self.drop = nn.Dropout(dropout)

    def ff(self, x):
        h = self.fc(x)
        if mlp == 'swiglu':
            gate, h = mx.split(h, 2, axis=-1)
            h = nn.silu(gate) * h
        else:
            h = nn.gelu(h)
        return self.drop(self.fc_proj(h))

    def __call__(self, x):
        if norm_first:
            x = x + self.attn(self.ln1(x))
            return x + self.ff(self.ln2(x))
        x = self.ln1(x + self.attn(x))
        return self.ln2(x + self.ff(x))


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        if pos_enc == 'learned':
            self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = [Block() for _ in range(n_layer)]
        self.ln_f = Norm()
        if not tie_embeddings:
            self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def __call__(self, idx):
        x = self.tok_emb(idx)
        if pos_enc == 'learned':
            x = x + self.pos_emb(mx.arange(idx.shape[1]))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.tok_emb.as_linear(x) if tie_embeddings else self.lm_head(x)


def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x).astype(mx.float32), y, reduction='mean')


mx.random.seed(seed)
np.random.seed(seed)
os.makedirs(out_dir, exist_ok=True)

data_dir = os.path.join('data', dataset)
train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
meta = json.load(open(os.path.join(data_dir, 'meta.json')))
if 'chars' in meta:
    chars = meta['chars']
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    encode, decode = lambda s: [stoi[ch] for ch in s], lambda ids: ''.join(chars[i] for i in ids)
    token_bytes = [len(ch.encode('utf-8')) for ch in chars]
else:
    tok = Tokenizer(meta['pattern'], meta['merges'])
    vocab_size = meta['vocab_size']
    encode, decode = tok.encode, tok.decode
    token_bytes = [len(tok.vocab[i]) for i in range(vocab_size)]
token_bytes = mx.array(token_bytes, dtype=mx.float32)


def get_batch(split, ix=None):
    data = train_data if split == 'train' else val_data
    if ix is None:
        ix = np.random.randint(0, len(data) - block_size, batch_size)
    ix = np.asarray(ix)[:, None] + np.arange(block_size + 1)  # every window at once: (batch, block_size + 1)
    w = mx.array(data[ix].astype(np.int32))
    return w[:, :-1], w[:, 1:]


g = torch.Generator().manual_seed(0)  # the same eval windows as train.py
eval_ix = {'train': torch.randint(len(train_data) - block_size, (eval_iters, batch_size), generator=g).numpy(),
           'val': torch.randint(len(val_data) - block_size, (eval_iters, batch_size), generator=g).numpy()}
val_bytes_per_token = np.mean([token_bytes[get_batch('val', ix)[1]].mean().item() for ix in eval_ix['val']])


def estimate_loss():
    model.train(False)
    out = {split: np.mean([loss_fn(model, *get_batch(split, ix)).item() for ix in eval_ix[split]])
           for split in ['train', 'val']}
    model.train(True)
    out['bpb'] = out['val'] / math.log(2) / val_bytes_per_token
    return out


def full_val_bpb():
    model.train(False)
    starts = list(range(0, len(val_data) - block_size - 1, block_size))
    bits = nbytes = 0
    for i in range(0, len(starts), 64):
        x, y = get_batch('val', starts[i:i + 64])
        bits += loss_fn(model, x, y).item() * y.size / math.log(2)
        nbytes += token_bytes[y].sum().item()
    return bits / nbytes


def get_lr(it):
    """Linear warmup, then constant, wsd or cosine decay from learning_rate down to min_lr."""
    if it < warmup_iters:
        return learning_rate * (it + 1) / warmup_iters
    if schedule == 'constant':
        return learning_rate
    progress = (it - warmup_iters) / (max_iters - warmup_iters)
    if schedule == 'wsd':
        return learning_rate - max(0, (progress - 0.8) / 0.2) * (learning_rate - min_lr)
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (learning_rate - min_lr)


model = GPT(vocab_size)


def init(path, p):
    """The same start as model.py: small random weights (std 0.02), biases at zero, norms (any *ln*) untouched."""
    if path.endswith('bias'):
        return mx.zeros_like(p)
    if 'ln' in path:
        return p
    std = 0.02
    if scaled_init and path.endswith(('attn.proj.weight', 'fc_proj.weight')):
        std = 0.02 / math.sqrt(2 * n_layer)  # each block adds to the residual twice; keep the sum from growing
    return mx.random.normal(p.shape) * std


model.update(tree_map_with_path(init, model.parameters()))
if dtype == 'bfloat16':
    model.set_dtype(mx.bfloat16)
# bias_correction=True to match PyTorch's AdamW (MLX's default is False)
adamw = optim.AdamW(learning_rate=learning_rate, weight_decay=weight_decay, bias_correction=True)
if optimizer_name == 'lion':
    optimizer = optim.Lion(learning_rate=learning_rate, weight_decay=weight_decay)
elif optimizer_name == 'muon':
    # no weight decay for Muon: MLX adds it to the gradient *before* Muon normalizes the update, and at 0.1 it
    # drowned the real gradient (checkpoint 5: 1.13 bpb with it, see JOURNAL.md)
    muon = optim.Muon(learning_rate=muon_lr, weight_decay=0.0)
    optimizer = optim.MultiOptimizer([muon, adamw], [lambda path, p: 'blocks' in path and p.ndim == 2])
else:
    optimizer = adamw
optimizers = optimizer.optimizers if optimizer_name == 'muon' else [optimizer]
peak_lrs = [o.learning_rate.item() for o in optimizers]  # the schedule scales each one's own learning rate
n_params = sum(p.size for _, p in tree_flatten(model.parameters()))
print(f"MLX {mx.default_device()}, {n_params:,} parameters, {len(train_data):,} training tokens")

state = [model.state, optimizer.state, mx.random.state]


def step(x, y):
    loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
    grads, grad_norm = optim.clip_grad_norm(grads, grad_clip or 1e9)  # the norm before clipping
    optimizer.update(model, grads)
    return loss, grad_norm


if compile:
    step = partial(mx.compile, inputs=state, outputs=state)(step)

losses = estimate_loss()
print(f"step 0: val loss {losses['val']:.4f} (expected about ln({vocab_size}) = {math.log(vocab_size):.4f})")
log = open(os.path.join(out_dir, 'log.csv'), 'w')
log.write('step,train_loss,val_loss,val_bpb,grad_norm_max,tokens_per_sec,minutes\n')
mx.reset_peak_memory()
t0 = t_last = time.time()
last_it = 0
grad_norm_max = 0.0    # the biggest gradient since the last log line: spikes show up here
for it in range(1, max_iters + 1):
    for o, peak in zip(optimizers, peak_lrs):
        o.learning_rate = peak * get_lr(it - 1) / learning_rate
    loss, grad_norm = step(*get_batch('train'))
    mx.eval(state, grad_norm)  # lazy until here: now the GPU actually runs the step
    grad_norm_max = max(grad_norm_max, grad_norm.item())

    if it % eval_interval == 0 or it == max_iters:
        now = time.time()
        tokens_per_sec = (it - last_it) * batch_size * block_size / (now - t_last)
        losses = estimate_loss()
        eta = (max_iters - it) * (now - t0) / it / 60
        print(f"step {it}/{max_iters} ({100 * it // max_iters}%, ~{eta:.0f} min left): train {losses['train']:.4f}, "
              f"val {losses['val']:.4f} ({losses['bpb']:.4f} bpb), grad norm max {grad_norm_max:.2f}, "
              f"{tokens_per_sec:,.0f} tokens/s", flush=True)
        log.write(f"{it},{losses['train']:.4f},{losses['val']:.4f},{losses['bpb']:.4f},{grad_norm_max:.3f},"
                  f"{tokens_per_sec:.0f},{(now - t0) / 60:.2f}\n")
        log.flush()
        t_last, last_it, grad_norm_max = time.time(), it, 0.0

minutes = (time.time() - t0) / 60
peak_mb = mx.get_peak_memory() / 1e6
print(f"done in {minutes:.1f} minutes, peak memory {peak_mb:,.0f} MB")
final = {'params': n_params, 'minutes': round(minutes, 2), 'peak_memory_mb': round(peak_mb)}
if final_exam:
    final['val_bpb_full'] = round(full_val_bpb(), 4)
    print(f"whole val set: {final['val_bpb_full']:.4f} bits per byte")
json.dump(final, open(os.path.join(out_dir, 'final.json'), 'w'), indent=2)
json.dump(settings, open(os.path.join(out_dir, 'settings.json'), 'w'), indent=2)
model.save_weights(os.path.join(out_dir, 'model.safetensors'))  # stays on this machine (.gitignore)

# a sample, one token at a time
model.train(False)
idx = mx.array([encode(start)])
mx.random.seed(42)
for _ in range(500):
    logits = model(idx[:, -block_size:])[:, -1, :] / 0.8
    idx = mx.concatenate([idx, mx.random.categorical(logits)[:, None]], axis=1)
text = decode(idx[0].tolist())
open(os.path.join(out_dir, 'samples.txt'), 'w').write(text)
print(text)
