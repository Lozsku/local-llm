"""
Download Tiny Shakespeare and turn the text into numbers: one token per character.
Run once:  uv run data/shakespeare/prepare.py
"""
import os
import json
import urllib.request
import numpy as np

here = os.path.dirname(__file__)  # files are written next to this script
url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
path = os.path.join(here, 'input.txt')
if not os.path.exists(path):
    urllib.request.urlretrieve(url, path)
text = open(path, encoding='utf-8').read()

# the vocabulary is simply every distinct character in the text
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}  # string -> integer
data = np.array([stoi[ch] for ch in text], dtype=np.uint16)

# first 90% for training, last 10% for validation
n = int(0.9 * len(data))
data[:n].tofile(os.path.join(here, 'train.bin'))
data[n:].tofile(os.path.join(here, 'val.bin'))
json.dump({'chars': chars}, open(os.path.join(here, 'meta.json'), 'w'))

print(f"{len(text):,} characters, vocab size {len(chars)}")
print(f"train {n:,} tokens, val {len(data) - n:,} tokens")
