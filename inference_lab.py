"""
Checkpoint 8 experiments on trained models. Each one writes experiments/cp8/<name>.json.

    uv run inference_lab.py cache          # KV cache vs recomputing everything, as the text gets longer
    uv run inference_lab.py sampling       # greedy, temperature, top-k, top-p, min-p, repetition penalty
    uv run inference_lab.py quantize       # fp32 / bf16 / int8 / int4: size, speed, score
    uv run inference_lab.py speculative    # a small model drafts, the big one checks
    uv run inference_lab.py batching       # 1 to 32 stories at once
    uv run inference_lab.py context        # texts longer than the 128 tokens the models were trained on

Speed numbers need a quiet GPU: run these with nothing else training. Run them one at a time: each is a few
minutes and stays under generate.py's 3 GB memory limit (an uncapped first version froze the Mac).
"""
import os
import sys
import json
import math
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from generate import load, generate, check_memory

BIG, DRAFT, JUDGE, SMALL = ('experiments/cp7-size-31M', 'experiments/cp7-iso-3.4M', 'experiments/cp7-size-19M',
                            'experiments/cp7-size-1.3M')
PROMPT = 'Once upon a time'
os.makedirs('experiments/cp8', exist_ok=True)


def save(name, result):
    json.dump(result, open(f'experiments/cp8/{name}.json', 'w'), indent=2)
    print(f'saved experiments/cp8/{name}.json')


def token_bytes(settings):
    from bpe import Tokenizer
    meta = json.load(open(f"data/{settings['dataset']}/meta.json"))
    tok = Tokenizer(meta['pattern'], meta['merges'])
    return np.array([len(tok.vocab[i]) for i in range(meta['vocab_size'])], dtype=np.float64)


def val_windows(settings, T, max_windows=None):
    val = np.memmap(f"data/{settings['dataset']}/val.bin", dtype=np.uint16, mode='r')
    starts = np.arange(0, len(val) - T - 1, T)[:max_windows]
    return val, starts


def token_losses(model, settings, T=128, max_windows=None, batch=64):
    """Loss (nats) of every predicted token in non-overlapping val windows of length T: (windows, T), and targets."""
    val, starts = val_windows(settings, T, max_windows)
    losses, targets = [], []
    for i in range(0, len(starts), batch):
        w = mx.array(val[starts[i:i + batch, None] + np.arange(T + 1)].astype(np.int32))
        check_memory()
        logits, _ = model(w[:, :-1])
        loss = nn.losses.cross_entropy(logits.astype(mx.float32), w[:, 1:], reduction='none')
        mx.eval(loss)
        losses.append(np.array(loss))
        targets.append(np.array(w[:, 1:]))
    return np.concatenate(losses), np.concatenate(targets)


def bpb(losses, targets, tb):
    return float(losses.sum() / math.log(2) / tb[targets].sum())


def weight_bytes(model):
    return sum(p.nbytes for _, p in tree_flatten(model.parameters()))


def speed(model, encode, n=200, batch=1, **kw):
    """Tokens per second writing n tokens (after one warm-up run so kernels are compiled)."""
    ids = mx.array([encode(PROMPT)] * batch)
    generate(model, ids, 8, temperature=0, **kw)
    t = time.time()
    generate(model, ids, n, temperature=0, **kw)
    return batch * n / (time.time() - t)


# -----------------------------------------------------------------------------
def cache():
    """Tokens/s with and without the KV cache. Without it, every step re-reads the whole text (no cropping)."""
    result = {}
    for run in (BIG, SMALL):
        model, encode, _, settings = load(run)
        c = model.c
        for n in (64, 256, 512):
            row = {}
            for use_cache in (True, False):
                ids = mx.array([encode(PROMPT)])
                if use_cache:
                    row['cache'] = speed(model, encode, n)
                else:
                    t = time.time()
                    for step in range(n):
                        if step % 16 == 0:
                            check_memory()
                        logits, _ = model(ids)                      # the whole text, every step
                        ids = mx.concatenate([ids, mx.argmax(logits[:, -1], axis=-1)[:, None]], axis=1)
                        mx.eval(ids)
                    row['no_cache'] = n / (time.time() - t)
            cache_mb = 2 * c.n_layer * (n + 4) * c.n_kv_head * (c.n_embd // c.n_head) * 4 / 1e6
            row['cache_mb'] = round(cache_mb, 2)
            row['speedup'] = round(row['cache'] / row['no_cache'], 2)
            print(f"{run} n={n}: cache {row['cache']:,.0f} tok/s, no cache {row['no_cache']:,.0f} tok/s, "
                  f"{row['speedup']}x, cache {row['cache_mb']} MB", flush=True)
            result[f'{run.split("-")[-1]} n={n}'] = row
            mx.clear_cache()
    save('cache', result)


def distinct_2(stories):
    bigrams = [tuple(w[i:i + 2]) for w in (s.split() for s in stories) for i in range(len(w) - 1)]
    return len(set(bigrams)) / max(1, len(bigrams))


def repetition(story):
    """Share of word 4-grams that already appeared earlier in the same story."""
    w = story.split()
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return sum(g in set(grams[:i]) for i, g in enumerate(grams)) / max(1, len(grams))


def sampling():
    """20 stories per setting from the 31M model. Diversity, repetition, and how natural the 19M model finds them."""
    model, encode, decode, settings = load(BIG)
    judge, _, _, _ = load(JUDGE)
    tb = token_bytes(settings)
    configs = {'greedy': dict(temperature=0), 'temp 0.5': dict(temperature=0.5), 'temp 0.8': dict(temperature=0.8),
               'temp 1.0': dict(temperature=1.0), 'temp 1.2': dict(temperature=1.2),
               'top-k 40': dict(temperature=1.0, top_k=40), 'top-p 0.9': dict(temperature=1.0, top_p=0.9),
               'min-p 0.1': dict(temperature=1.0, min_p=0.1),
               'greedy + rep 1.3': dict(temperature=0, repetition_penalty=1.3),
               'temp 0.8 + rep 1.3': dict(temperature=0.8, repetition_penalty=1.3)}
    result = {}
    ids = mx.array([encode(PROMPT)] * 20)
    n = 128 - ids.shape[1]  # stay inside the judge's 128-token training length
    for name, kw in configs.items():
        mx.random.seed(0)
        out = generate(model, ids, n, **kw)
        logits, _ = judge(out[:, :-1])
        loss = nn.losses.cross_entropy(logits, out[:, 1:], reduction='none')[:, ids.shape[1] - 1:]
        judged = float(loss.sum().item() / math.log(2) / tb[np.array(out[:, ids.shape[1]:])].sum())
        stories = [decode(r) for r in out.tolist()]
        result[name] = {'distinct_2': round(distinct_2(stories), 3),
                        'repetition': round(float(np.mean([repetition(s) for s in stories])), 3),
                        'judge_bpb': round(judged, 3), 'examples': stories[:2]}
        print(f"{name:20s} distinct-2 {result[name]['distinct_2']:.3f}  repetition {result[name]['repetition']:.3f}  "
              f"judge {judged:.3f} bpb")
    save('sampling', result)


def quantize():
    """Score on the whole val set, weight size and generation speed for each precision."""
    result = {}
    for run in (BIG, DRAFT, SMALL):
        for q in ('fp32', 'bf16', 8, 4):
            model, encode, _, settings = load(run, q if isinstance(q, int) else 0)
            if q == 'bf16':
                model.set_dtype(mx.bfloat16)
            n_total = sum(p.size for _, p in tree_flatten(load(run)[0].parameters()))
            quantized = sum(m.weight.size * (32 // m.bits) for _, m in model.named_modules()
                            if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)))
            t = time.time()
            score = bpb(*token_losses(model, settings), token_bytes(settings))
            row = {'val_bpb': round(score, 4), 'mb': round(weight_bytes(model) / 1e6, 1),
                   'tokens_per_s': round(speed(model, encode)), 'share_quantized': round(quantized / n_total, 2)}
            print(f"{run} {q}: {row} (exam {time.time() - t:.0f} s)", flush=True)
            del model
            mx.clear_cache()
            result[f'{run.split("-")[-1]} {q}'] = row
    save('quantize', result)


def trim(cache, length):
    return [(k[:, :, :length], v[:, :, :length]) for k, v in cache]


def speculative_decode(target, draft, prompt, n, k):
    """Greedy speculative decoding. The draft guesses k tokens; the target checks them all in one call and keeps the
    longest run it agrees with, plus its own next token. Both caches cover every token except the newest one."""
    seq = list(prompt)
    _, t_cache = target(mx.array([seq[:-1]]))
    _, d_cache = draft(mx.array([seq[:-1]]))
    rounds = accepted = 0
    while len(seq) - len(prompt) < n:
        base = len(seq) - 1                      # tokens in both caches
        guesses, tok = [], seq[-1]
        for _ in range(k):                       # draft: k guesses, one token at a time (it is small and fast)
            logits, d_cache = draft(mx.array([[tok]]), d_cache)
            tok = mx.argmax(logits[0, -1]).item()
            guesses.append(tok)
        logits, t_cache = target(mx.array([[seq[-1]] + guesses]), t_cache)  # target: all k + 1 positions at once
        choice = mx.argmax(logits[0], axis=-1).tolist()                     # what the target would write at each
        ok = 0
        while ok < k and guesses[ok] == choice[ok]:
            ok += 1
        seq += guesses[:ok] + [choice[ok]]       # the agreed guesses, then the target's own next token
        if ok == k:                              # all accepted: the draft never read its own last guess yet
            _, d_cache = draft(mx.array([[guesses[-1]]]), d_cache)
        t_cache, d_cache = trim(t_cache, base + 1 + ok), trim(d_cache, base + 1 + ok)
        rounds, accepted = rounds + 1, accepted + ok
    return seq[len(prompt):len(prompt) + n], rounds, accepted


def speculative():
    target, encode, decode, _ = load(BIG)
    draft, _, _, _ = load(DRAFT)
    prompt, n = encode(PROMPT), 200
    speculative_decode(target, draft, prompt, 16, 4)      # warm-up
    t = time.time()
    plain = generate(target, mx.array([prompt]), n, temperature=0)[0, len(prompt):].tolist()
    base_speed = n / (time.time() - t)
    t = time.time()
    generate(draft, mx.array([prompt]), n, temperature=0)
    result = {'target alone tok/s': round(base_speed), 'draft alone tok/s': round(n / (time.time() - t))}
    for k in (1, 2, 3, 4, 6, 8):
        t = time.time()
        out, rounds, accepted = speculative_decode(target, draft, prompt, n, k)
        s = n / (time.time() - t)
        same = sum(a == b for a, b in zip(out, plain)) / n
        result[f'k={k}'] = {'tok/s': round(s), 'speedup': round(s / base_speed, 2),
                            'acceptance': round(accepted / (rounds * k), 3), 'tokens per target call': round(n / rounds, 2),
                            'same as target alone': round(same, 3)}
        print(f'k={k}: {result[f"k={k}"]}')
    result['text'] = decode(prompt + out)
    save('speculative', result)


def batching():
    model, encode, _, _ = load(BIG)
    result = {}
    for b in (1, 2, 4, 8, 16):
        mx.reset_peak_memory()
        total = speed(model, encode, n=128, batch=b)
        result[f'batch {b}'] = {'total tok/s': round(total), 'per story tok/s': round(total / b),
                                'ms per step': round(1000 * b / total, 1),
                                'peak MB': round(mx.get_peak_memory() / 1e6)}
        print(f'batch {b}: {result[f"batch {b}"]}')
    save('batching', result)


def context():
    """Bits per byte by position, on 512-token windows, for models trained on 128-token windows."""
    runs = {'RoPE': 'experiments/cp6-v2', 'ALiBi': 'experiments/cp6-alibi', 'no position': 'experiments/cp6-nopos',
            'learned (GPT-2 baseline)': 'experiments/cp6-baseline'}
    buckets = [(0, 128), (128, 256), (256, 512)]
    result = {}
    for name, run in runs.items():
        model, _, _, settings = load(run)
        tb = token_bytes(settings)
        T = 128 if settings['pos_enc'] == 'learned' else 512  # a learned table only has 128 positions
        losses, targets = token_losses(model, settings, T=T, max_windows=2000 if T == 512 else 8000, batch=8)
        result[name] = {f'{a}-{b}': round(bpb(losses[:, a:b], targets[:, a:b], tb), 4)
                        for a, b in buckets if b <= T}
        print(name, result[name], flush=True)
        mx.clear_cache()
    save('context', result)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
