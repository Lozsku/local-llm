"""
Turn TinyStories into numbers, one token per character (better tokenizers come in checkpoint 2).

    uv run data/tinystories/prepare.py          # cleaned   -> data/tinystories/
    uv run data/tinystories/prepare.py raw      # as it is  -> data/tinystories_raw/

Cleaning is based on what explore.py found: curly quotes and dashes become plain ASCII,
then stories that still have unusual characters, or that stop mid-sentence, are dropped.
"""
import os
import sys
import json
import numpy as np

here = os.path.dirname(__file__)
clean = 'raw' not in sys.argv
out = here if clean else os.path.join(here, '..', 'tinystories_raw')
os.makedirs(out, exist_ok=True)

replacements = {'“': '"', '”': '"', '‘': "'", '’': "'", '´': "'",
                '–': '-', '—': '-', '…': '...', '\xa0': ' ', '​': '', ' ': ' '}


def load(name):
    text = open(os.path.join(here, name), encoding='utf-8').read()
    stories = [s.strip() for s in text.split('<|endoftext|>')]
    stories = [s for s in stories if s]
    if not clean:
        return stories
    kept = []
    dropped = {'unusual characters': 0, 'stops mid-sentence': 0}
    for s in stories:
        for a, b in replacements.items():
            s = s.replace(a, b)
        if not s.isascii():
            dropped['unusual characters'] += 1
        elif s[-1] not in '.!?"\'':
            dropped['stops mid-sentence'] += 1
        else:
            kept.append(s)
    kept = list(dict.fromkeys(kept))  # remove exact duplicates, keep the order
    print(f"{name}: kept {len(kept):,} of {len(stories):,} stories, dropped {dropped}")
    return kept


train = load('train.txt')
val = load('valid.txt')

# stories have line breaks inside them, so mark the end of each story with the dataset's own marker
train_text = ''.join(s + '\n<|endoftext|>\n' for s in train)
val_text = ''.join(s + '\n<|endoftext|>\n' for s in val)
chars = sorted(set(train_text) | set(val_text))
print(f"vocab size {len(chars)}")


def encode(text, path):
    """Character -> number, done in chunks with numpy so 2 billion characters take seconds, not hours."""
    lookup = np.zeros(max(ord(c) for c in chars) + 1, dtype=np.uint16)
    for i, c in enumerate(chars):
        lookup[ord(c)] = i
    with open(path, 'wb') as f:
        for start in range(0, len(text), 100_000_000):
            codes = np.frombuffer(text[start:start + 100_000_000].encode('utf-32-le'), dtype=np.uint32)
            lookup[codes].tofile(f)
    print(f"{path}: {len(text):,} tokens")


encode(train_text, os.path.join(out, 'train.bin'))
encode(val_text, os.path.join(out, 'val.bin'))
json.dump({'chars': chars}, open(os.path.join(out, 'meta.json'), 'w'))
