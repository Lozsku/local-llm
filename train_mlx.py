"""
The same GPT and the same training as model.py + train.py, written in Apple's MLX instead of PyTorch.
It takes the same settings and writes the same log.csv, so runs from both can be plotted together.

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
learning_rate = 1e-3
min_lr = 1e-4
warmup_iters = 100
weight_decay = 0.1
grad_clip = 1.0
eval_interval = 250
eval_iters = 50
start = '\n'
dtype = 'float32'      # or 'bfloat16': the whole model in 16 bits
compile = True         # mx.compile the training step
final_exam = True      # bits per byte on the whole val set at the end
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
# -----------------------------------------------------------------------------


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)

    def __call__(self, x):
        B, T, C = x.shape
        q, k, v = mx.split(self.qkv(x), 3, axis=-1)
        q, k, v = [a.reshape(B, T, n_head, C // n_head).transpose(0, 2, 1, 3) for a in (q, k, v)]
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=(C // n_head) ** -0.5, mask='causal')
        return self.proj(y.transpose(0, 2, 1, 3).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.attn = Attention()
        self.fc, self.fc_proj = nn.Linear(n_embd, 4 * n_embd), nn.Linear(4 * n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.drop(self.fc_proj(nn.gelu(self.fc(self.ln2(x)))))


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = [Block() for _ in range(n_layer)]
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def __call__(self, idx):
        x = self.tok_emb(idx) + self.pos_emb(mx.arange(idx.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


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
    if it < warmup_iters:
        return learning_rate * (it + 1) / warmup_iters
    progress = (it - warmup_iters) / (max_iters - warmup_iters)
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (learning_rate - min_lr)


model = GPT(vocab_size)
# the same start as model.py: small random weights (std 0.02), biases at zero
model.update(tree_map_with_path(
    lambda path, p: mx.zeros_like(p) if path.endswith('bias') else
    (mx.random.normal(p.shape) * 0.02 if path.endswith('weight') and 'ln' not in path else p), model.parameters()))
if dtype == 'bfloat16':
    model.set_dtype(mx.bfloat16)
# bias_correction=True to match PyTorch's AdamW (MLX's default is False)
optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=weight_decay, bias_correction=True)
n_params = sum(p.size for _, p in tree_flatten(model.parameters()))
print(f"MLX {mx.default_device()}, {n_params:,} parameters, {len(train_data):,} training tokens")

state = [model.state, optimizer.state, mx.random.state]


def step(x, y):
    loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
    grads, _ = optim.clip_grad_norm(grads, grad_clip)
    optimizer.update(model, grads)
    return loss


if compile:
    step = partial(mx.compile, inputs=state, outputs=state)(step)

losses = estimate_loss()
print(f"step 0: val loss {losses['val']:.4f} (expected about ln({vocab_size}) = {math.log(vocab_size):.4f})")
log = open(os.path.join(out_dir, 'log.csv'), 'w')
log.write('step,train_loss,val_loss,val_bpb,tokens_per_sec,minutes\n')
mx.reset_peak_memory()
t0 = t_last = time.time()
last_it = 0
for it in range(1, max_iters + 1):
    optimizer.learning_rate = get_lr(it - 1)
    loss = step(*get_batch('train'))
    mx.eval(state)  # lazy until here: now the GPU actually runs the step

    if it % eval_interval == 0 or it == max_iters:
        now = time.time()
        tokens_per_sec = (it - last_it) * batch_size * block_size / (now - t_last)
        losses = estimate_loss()
        print(f"step {it}: train {losses['train']:.4f}, val {losses['val']:.4f} ({losses['bpb']:.4f} bpb), "
              f"{tokens_per_sec:,.0f} tokens/s")
        log.write(f"{it},{losses['train']:.4f},{losses['val']:.4f},{losses['bpb']:.4f},{tokens_per_sec:.0f},"
                  f"{(now - t0) / 60:.2f}\n")
        log.flush()
        t_last, last_it = time.time(), it

minutes = (time.time() - t0) / 60
peak_mb = mx.get_peak_memory() / 1e6
print(f"done in {minutes:.1f} minutes, peak memory {peak_mb:,.0f} MB")
final = {'params': n_params, 'minutes': round(minutes, 2), 'peak_memory_mb': round(peak_mb)}
if final_exam:
    final['val_bpb_full'] = round(full_val_bpb(), 4)
    print(f"whole val set: {final['val_bpb_full']:.4f} bits per byte")
json.dump(final, open(os.path.join(out_dir, 'final.json'), 'w'), indent=2)
json.dump(settings, open(os.path.join(out_dir, 'settings.json'), 'w'), indent=2)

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
