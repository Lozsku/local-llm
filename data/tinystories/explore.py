"""
A first look at TinyStories, before deciding how to clean it.
How many stories? How long? Which characters? Any duplicates? Any overlap between train and val?

    uv run data/tinystories/explore.py
"""
import os
import collections
import numpy as np

here = os.path.dirname(__file__)


def load(name):
    text = open(os.path.join(here, name), encoding='utf-8').read()
    stories = [s.strip() for s in text.split('<|endoftext|>')]
    return text, [s for s in stories if s]  # drop empty pieces


text, stories = load('train.txt')
_, val_stories = load('valid.txt')

# --- size and length ------------------------------------------------------
lengths = np.array([len(s) for s in stories])
print(f"train: {len(stories):,} stories, {len(text):,} characters")
print(f"val:   {len(val_stories):,} stories")
print("story length in characters:")
for p in [0, 1, 10, 50, 90, 99, 100]:
    print(f"  {p:3d}th percentile: {int(np.percentile(lengths, p)):,}")

# --- characters -----------------------------------------------------------
counts = collections.Counter(text)
non_ascii = {ch: n for ch, n in counts.items() if ord(ch) > 127}
print(f"\n{len(counts)} distinct characters, {len(counts) - len(non_ascii)} of them plain ASCII")
print(f"non-ASCII characters: {len(non_ascii)} kinds, {sum(non_ascii.values()):,} occurrences "
      f"({sum(non_ascii.values()) / len(text):.4%} of all characters)")
print("most common non-ASCII characters:")
for ch, n in sorted(non_ascii.items(), key=lambda kv: -kv[1])[:15]:
    i = text.index(ch)
    context = text[max(0, i - 25):i + 25].replace('\n', ' ')
    print(f"  {ch!r:8} U+{ord(ch):04X} {n:>9,}   ...{context}...")

# --- duplicates and overlap -----------------------------------------------
unique = set(stories)
print(f"\nexact duplicate stories in train: {len(stories) - len(unique):,}")
in_both = sum(1 for s in val_stories if s in unique)
print(f"val stories that also appear in train: {in_both:,} of {len(val_stories):,}")

# --- odd stories ----------------------------------------------------------
short = [s for s in stories if len(s) < 100]
print(f"\nstories under 100 characters: {len(short):,}. Examples:")
for s in short[:5]:
    print(f"  {s!r}")
print(f"\nfirst train story starts: {stories[0][:60]!r}")
print(f"first val story starts:   {val_stories[0][:60]!r}")
