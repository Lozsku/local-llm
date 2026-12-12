"""
Train a small GPT.

    uv run train.py                                  # default settings below
    uv run train.py config/tinystories.py            # settings from a file
    uv run train.py --seed=2 --out_dir=experiments/seed2   # change one thing
"""
import os
import sys
import json
import math
import time
from ast import literal_eval
import numpy as np
import torch
from model import GPT, GPTConfig
from bpe import Tokenizer

# -----------------------------------------------------------------------------
# settings
out_dir = 'experiments/smoke'
dataset = 'shakespeare'
train_tokens = 0       # use only the first N training tokens (0 = all of them)
seed = 1337
# model
block_size = 128
n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.1
# training
batch_size = 32
max_iters = 2000
learning_rate = 1e-3
min_lr = 1e-4          # learning rate at the end of training
warmup_iters = 100     # ramp up the learning rate over the first steps
weight_decay = 0.1
grad_clip = 1.0
eval_interval = 250
eval_iters = 50
start = '\n'          # generated samples begin with this text
dtype = 'float32'      # or 'bfloat16': mixed precision, the big matrix multiplies in 16 bits (autocast)
compile = False        # torch.compile the model into fused GPU kernels
final_exam = True      # bits per byte on the whole val set at the end
# -----------------------------------------------------------------------------
setting_names = [k for k, v in globals().items() if isinstance(v, (int, float, str)) and not k.startswith('_')]
# override the settings: a config file runs as Python, --key=value changes one setting
for arg in sys.argv[1:]:
    if arg.startswith('--'):
        key, val = arg[2:].split('=', 1)
        assert key in globals(), f"unknown setting: {key}"
        try:
            globals()[key] = literal_eval(val)  # numbers, True/False, lists
        except (ValueError, SyntaxError):
            globals()[key] = val                # plain strings
    else:
        exec(open(arg).read())
settings = {k: globals()[k] for k in setting_names}  # saved with the run
# -----------------------------------------------------------------------------

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(seed)
os.makedirs(out_dir, exist_ok=True)

# data: the token files from prepare.py, read straight from disk
data_dir = os.path.join('data', dataset)
train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
meta = json.load(open(os.path.join(data_dir, 'meta.json')))
if 'chars' in meta:  # one token per character
    chars = meta['chars']
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[ch] for ch in s]
    decode = lambda ids: ''.join(chars[i] for i in ids)
    token_bytes = [len(ch.encode('utf-8')) for ch in chars]
else:                # our BPE, from prepare_bpe.py
    tok = Tokenizer(meta['pattern'], meta['merges'])
    vocab_size = meta['vocab_size']
    encode, decode = tok.encode, tok.decode
    token_bytes = [len(tok.vocab[i]) for i in range(vocab_size)]
# how many bytes of text each token stands for, to turn loss per token into bits per byte
token_bytes = torch.tensor(token_bytes, dtype=torch.float32, device=device)
if train_tokens:
    train_data = train_data[:train_tokens]


def get_batch(split, ix=None):
    """Pick batch_size windows (random unless given). y is x shifted by one: the model learns to predict the next token."""
    data = train_data if split == 'train' else val_data
    if ix is None:
        ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


# evaluation always uses the same windows, so every run is scored on exactly the same text
g = torch.Generator().manual_seed(0)
eval_ix = {'train': torch.randint(len(train_data) - block_size, (eval_iters, batch_size), generator=g),
           'val': torch.randint(len(val_data) - block_size, (eval_iters, batch_size), generator=g)}
# bits per byte = loss per token (in nats) / ln(2) / bytes per token. Unlike loss, it compares across tokenizers.
val_bytes_per_token = torch.stack([token_bytes[get_batch('val', ix)[1]].mean() for ix in eval_ix['val']]).mean().item()


@torch.no_grad()
def estimate_loss():
    """Average loss over the same eval_iters batches every time."""
    model.eval()
    out = {}
    for split in ['train', 'val']:
        losses = [model(*get_batch(split, ix))[1].item() for ix in eval_ix[split]]
        out[split] = sum(losses) / len(losses)
    model.train()
    out['bpb'] = out['val'] / math.log(2) / val_bytes_per_token
    return out


@torch.no_grad()
def full_val_bpb():
    """The final exam: bits per byte over the whole val set, cut into windows of block_size, 64 at a time."""
    model.eval()
    starts = range(0, len(val_data) - block_size - 1, block_size)
    bits = nbytes = 0
    for i in range(0, len(starts), 64):
        x, y = get_batch('val', starts[i:i + 64])
        bits += model(x, y)[1].item() * y.numel() / math.log(2)  # mean loss x tokens = total loss
        nbytes += token_bytes[y].sum().item()
    model.train()
    return bits / nbytes


def get_lr(it):
    """Linear warmup, then cosine decay from learning_rate down to min_lr."""
    if it < warmup_iters:
        return learning_rate * (it + 1) / warmup_iters
    progress = (it - warmup_iters) / (max_iters - warmup_iters)
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (learning_rate - min_lr)


config = GPTConfig(vocab_size=vocab_size, block_size=block_size, n_layer=n_layer,
                   n_head=n_head, n_embd=n_embd, dropout=dropout)
model = GPT(config).to(device)
train_model = torch.compile(model) if compile else model
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
n_params = sum(p.numel() for p in model.parameters())
n_vocab_params = 2 * vocab_size * n_embd  # token embedding + output layer, the parts that grow with the vocabulary
print(f"device {device}, {n_params:,} parameters ({n_vocab_params / n_params:.0%} in the vocabulary layers), "
      f"{len(train_data):,} training tokens")

# sanity check: an untrained model guesses every character equally, so loss should be ln(vocab_size)
losses = estimate_loss()
print(f"step 0: val loss {losses['val']:.4f} (expected about ln({vocab_size}) = {math.log(vocab_size):.4f})")

log = open(os.path.join(out_dir, 'log.csv'), 'w')
log.write('step,train_loss,val_loss,val_bpb,tokens_per_sec,minutes\n')
t0 = t_last = time.time()
last_it = 0
for it in range(1, max_iters + 1):
    for group in optimizer.param_groups:
        group['lr'] = get_lr(it - 1)

    x, y = get_batch('train')
    with torch.autocast(device, dtype=torch.bfloat16, enabled=dtype == 'bfloat16'):
        logits, loss = train_model(x, y)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)  # stop rare huge updates
    optimizer.step()

    if it % eval_interval == 0 or it == max_iters:
        if device == 'mps':
            torch.mps.synchronize()  # wait for the GPU to finish, so the timing is honest
        now = time.time()
        tokens_per_sec = (it - last_it) * batch_size * block_size / (now - t_last)
        losses = estimate_loss()
        print(f"step {it}: train {losses['train']:.4f}, val {losses['val']:.4f} ({losses['bpb']:.4f} bpb), "
              f"{tokens_per_sec:,.0f} tokens/s")
        log.write(f"{it},{losses['train']:.4f},{losses['val']:.4f},{losses['bpb']:.4f},{tokens_per_sec:.0f},"
                  f"{(now - t0) / 60:.2f}\n")
        log.flush()
        t_last, last_it = time.time(), it  # don't count evaluation time as training time

minutes = (time.time() - t0) / 60
print(f"done in {minutes:.1f} minutes")
final = {'params': n_params, 'vocab_params': n_vocab_params, 'minutes': round(minutes, 2),
         'gpu_memory_mb': round(torch.mps.driver_allocated_memory() / 1e6)}
if final_exam:
    final['val_bpb_full'] = round(full_val_bpb(), 4)
    print(f"whole val set: {final['val_bpb_full']:.4f} bits per byte")
json.dump(final, open(os.path.join(out_dir, 'final.json'), 'w'), indent=2)

# save the settings, a sample of generated text and the model
json.dump(settings, open(os.path.join(out_dir, 'settings.json'), 'w'), indent=2)
model.eval()
torch.manual_seed(42)
start_ids = torch.tensor([encode(start)], device=device)
text = decode(model.generate(start_ids, 500, temperature=0.8)[0].tolist())
open(os.path.join(out_dir, 'samples.txt'), 'w').write(text)
print(text)
torch.save({'model': model.state_dict(), 'config': config.__dict__}, os.path.join(out_dir, 'model.pt'))
