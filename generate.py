"""
Write text with a trained MLX model (any run folder with a model.safetensors).

    uv run generate.py experiments/cp7-size-31M "Once upon a time" --max_new_tokens=300 --temperature=0.8

Settings below can be changed with --name=value. Prints the text, then the speed.
"""
import sys
import json
import time
from ast import literal_eval
import mlx.core as mx
import mlx.nn as nn
from bpe import Tokenizer
from model_mlx import GPT, Config

# -----------------------------------------------------------------------------
max_new_tokens = 300
temperature = 0.8          # 0 = greedy: always the most likely token
top_k = 0                  # keep only the k most likely tokens (0 = off)
top_p = 1.0                # keep the smallest set of tokens whose probabilities add up to p (1.0 = off)
min_p = 0.0                # drop tokens less likely than min_p × the top token's probability (0 = off)
repetition_penalty = 1.0   # >1 makes tokens already in the text less likely (1.0 = off)
use_cache = True           # KV cache: run only the new token through the model each step
quantize = 0               # 0 = full precision, or 8 / 4 bits per weight
num_samples = 1            # stories written at once (a batch)
seed = 42
# -----------------------------------------------------------------------------

# Safety (checkpoint 8: an uncapped run filled the 16 GB Mac and froze it). MLX keeps freed GPU buffers for reuse, by
# default up to more than all of RAM, and generation needs a new buffer size every step, so that cache never stops
# growing. Cap both, and stop ourselves if active + cached memory still goes over: MLX's limit is only a guideline.
MEMORY_LIMIT_GB, CACHE_LIMIT_GB = 3, 0.5
mx.set_memory_limit(int(MEMORY_LIMIT_GB * 2 ** 30))
mx.set_cache_limit(int(CACHE_LIMIT_GB * 2 ** 30))


def check_memory():
    used = (mx.get_active_memory() + mx.get_cache_memory()) / 2 ** 30
    if used > MEMORY_LIMIT_GB:
        raise MemoryError(f'using {used:.1f} GB, over the {MEMORY_LIMIT_GB} GB safety limit: stopped')
    return used


def load(out_dir, quantize=0):
    """The model, its tokenizer (encode, decode) and the run's settings."""
    settings = json.load(open(f'{out_dir}/settings.json'))
    meta = json.load(open(f"data/{settings['dataset']}/meta.json"))
    model = GPT(Config.from_settings(settings, vocab_size=meta['vocab_size']))
    model.load_weights(f'{out_dir}/model.safetensors')
    if quantize:
        # MLX quantizes in groups of 64 inputs; a layer whose input size doesn't split into 64s stays full precision
        nn.quantize(model, group_size=64, bits=quantize,
                    class_predicate=lambda _, m: hasattr(m, 'to_quantized') and m.weight.shape[-1] % 64 == 0)
    model.eval()
    tok = Tokenizer(meta['pattern'], meta['merges'])
    return model, tok.encode, tok.decode, settings


def pick(logits, seen, temperature=0.8, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0):
    """Choose the next token for each row of logits (batch, vocab)."""
    if repetition_penalty != 1.0:  # CTRL-style: shrink the score of every token that is already in the text
        logits = mx.where(seen > 0, mx.where(logits > 0, logits / repetition_penalty, logits * repetition_penalty),
                          logits)
    if temperature == 0:
        return mx.argmax(logits, axis=-1)
    logits = logits / temperature
    if top_k:
        kth = mx.sort(logits, axis=-1)[:, -top_k][:, None]
        logits = mx.where(logits < kth, -mx.inf, logits)
    probs = mx.softmax(logits, axis=-1)
    if top_p < 1.0:
        sorted_probs = mx.sort(probs, axis=-1)[:, ::-1]
        before = mx.cumsum(sorted_probs, axis=-1) - sorted_probs   # probability mass of all more-likely tokens
        smallest_kept = mx.min(mx.where(before < top_p, sorted_probs, mx.inf), axis=-1, keepdims=True)
        logits = mx.where(probs < smallest_kept, -mx.inf, logits)
    if min_p > 0:
        logits = mx.where(probs < min_p * probs.max(axis=-1, keepdims=True), -mx.inf, logits)
    return mx.random.categorical(logits)


def generate(model, ids, max_new_tokens, use_cache=True, **sampling):
    """ids: (batch, prompt length). Returns (batch, prompt length + max_new_tokens)."""
    block_size, vocab = model.c.block_size, mx.arange(model.c.vocab_size)
    track = sampling.get('repetition_penalty', 1.0) != 1.0
    seen = (vocab == ids[:, :, None]).any(axis=1) if track else None  # which tokens are already in each text
    logits, cache = model(ids)
    for step in range(max_new_tokens):
        if step % 16 == 0:
            check_memory()
        nxt = pick(logits[:, -1, :], seen, **sampling)
        if track:
            seen = seen | (vocab == nxt[:, None])
        ids = mx.concatenate([ids, nxt[:, None]], axis=1)
        if use_cache:
            logits, cache = model(nxt[:, None], cache)       # only the new token
        else:
            logits, _ = model(ids[:, -block_size:])          # the whole (cropped) text again
        mx.eval(ids, logits)
    return ids


if __name__ == '__main__':
    out_dir = sys.argv[1]
    prompt = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else 'Once upon a time'
    for arg in sys.argv[2:]:
        if arg.startswith('--'):
            key, val = arg[2:].split('=', 1)
            assert key in globals(), f'unknown setting: {key}'
            globals()[key] = literal_eval(val) if val not in ('True', 'False') else val == 'True'
    mx.random.seed(seed)
    model, encode, decode, settings = load(out_dir, quantize)
    ids = mx.array([encode(prompt)] * num_samples)
    t = time.time()
    out = generate(model, ids, max_new_tokens, use_cache, temperature=temperature, top_k=top_k, top_p=top_p,
                   min_p=min_p, repetition_penalty=repetition_penalty)
    seconds = time.time() - t
    for row in out.tolist():
        print(decode(row), '\n' + '-' * 80)
    print(f'{num_samples * max_new_tokens / seconds:,.0f} tokens/s ({num_samples} × {max_new_tokens} tokens in '
          f'{seconds:.2f} s), cache {use_cache}, quantize {quantize or "off"}')
