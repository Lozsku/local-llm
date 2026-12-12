"""
Byte Pair Encoding (BPE), written from scratch, following Karpathy's minbpe.

Start with 256 tokens, one per byte. Then, again and again: find the pair of neighbouring tokens that appears most
often, and give that pair a new token of its own. "t" + "h" -> "th", then "th" + "e" -> "the", and so on.

    uv run bpe.py      # learn 256 merges on 1 MB of TinyStories and show what it learned
"""
import json
import time
import numpy as np


def get_stats(ids):
    """Count how often each pair of neighbouring tokens appears."""
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, idx):
    """Replace every occurrence of `pair` with the new token `idx`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(idx)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:

    def __init__(self):
        self.merges = {}                                     # (token, token) -> new token
        self.vocab = {i: bytes([i]) for i in range(256)}     # token -> the bytes it stands for

    def train(self, text, vocab_size):
        ids = list(text.encode('utf-8'))
        for idx in range(256, vocab_size):
            stats = get_stats(ids)
            pair = max(stats, key=stats.get)                 # the most common pair
            ids = merge(ids, pair, idx)
            self.merges[pair] = idx
            self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]

    def encode(self, text):
        ids = list(text.encode('utf-8'))
        while len(ids) >= 2:
            stats = get_stats(ids)
            # apply merges in the order they were learned: the earliest learned pair that is present
            pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break                                        # nothing left to merge
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        return b''.join(self.vocab[i] for i in ids).decode('utf-8', errors='replace')


if __name__ == '__main__':
    # use the cleaned TinyStories text from checkpoint 1
    chars = json.load(open('data/tinystories/meta.json'))['chars']
    decode_chars = lambda a: ''.join(chars[i] for i in a)
    train_text = decode_chars(np.memmap('data/tinystories/train.bin', dtype=np.uint16, mode='r')[:1_000_000])
    val_text = decode_chars(np.memmap('data/tinystories/val.bin', dtype=np.uint16, mode='r')[:100_000])

    tok = Tokenizer()
    t = time.time()
    tok.train(train_text, vocab_size=512)
    print(f"learned {len(tok.merges)} merges on 1 MB in {time.time() - t:.0f} s")

    show = lambda i: repr(tok.vocab[i].decode('utf-8', errors='replace'))
    print("\nfirst 20 merges:")
    print('  ' + '  '.join(show(i) for i in range(256, 276)))
    print("\nlongest tokens:")
    print('  ' + '  '.join(show(i) for i in sorted(tok.vocab, key=lambda i: -len(tok.vocab[i]))[:15]))

    t = time.time()
    ids = tok.encode(val_text)
    print(f"\nencoded 100k characters of val text in {time.time() - t:.0f} s")
    print(f"compression: {len(val_text) / len(ids):.2f} characters per token (characters alone: 1.00)")
    print(f"round trip decode(encode(text)) == text: {tok.decode(ids) == val_text}")

    sentence = "Once upon a time, there was a little girl named Lily."
    print('\n' + ' | '.join(tok.decode([i]) for i in tok.encode(sentence)))
