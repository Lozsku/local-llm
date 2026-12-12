"""
Tokenize the cleaned TinyStories (from prepare.py) with our own BPE, GPT-2 split, at a chosen vocabulary size.

    uv run data/tinystories/prepare_bpe.py 4096         # writes data/ts-bpe4096/
    uv run data/tinystories/prepare_bpe.py 4096 1000    # 1000M characters of train: data/ts-bpe4096-1000M/

The tokenizer learns its merges on the first 10M characters (so the same vocabulary for any size). Then the first
100M characters of train (enough for a 5000-step run; or the number of millions given) and all of val are encoded.
"""
import os
import sys
import json
import time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))  # to find bpe.py
from bpe import Tokenizer, GPT2_SPLIT

vocab_size = int(sys.argv[1])
millions = int(sys.argv[2]) if len(sys.argv) > 2 else 100
here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, '..', f'ts-bpe{vocab_size}' + (f'-{millions}M' if millions != 100 else ''))
os.makedirs(out_dir, exist_ok=True)

# turn the character ids back into text (all 94 characters are ASCII, so one byte each)
table = np.frombuffer(''.join(json.load(open(os.path.join(here, 'meta.json')))['chars']).encode(), dtype=np.uint8)
read = lambda split, n=None: table[np.memmap(os.path.join(here, f'{split}.bin'), dtype=np.uint16, mode='r')[:n]].tobytes().decode()

t = time.time()
tok = Tokenizer(GPT2_SPLIT)
tok.train(read('train', 10_000_000), vocab_size)
print(f"learned {len(tok.merges)} merges in {time.time() - t:.0f} s")

for split, n in [('train', millions * 1_000_000), ('val', None)]:
    t = time.time()
    text = read(split, n)
    ids = []
    for i in range(0, len(text), 10_000_000):  # 10M characters at a time, kept as uint16 to keep memory low
        ids.append(np.array(tok.encode(text[i:i + 10_000_000]), dtype=np.uint16))
    ids = np.concatenate(ids)
    ids.tofile(os.path.join(out_dir, f'{split}.bin'))
    print(f"{split}: {len(text):,} characters -> {len(ids):,} tokens ({len(text) / len(ids):.2f} characters per token)"
          f" in {time.time() - t:.0f} s")

json.dump({'vocab_size': vocab_size, 'pattern': GPT2_SPLIT, 'merges': list(tok.merges)},
          open(os.path.join(out_dir, 'meta.json'), 'w'))
