"""
Byte Pair Encoding (BPE), written from scratch, following Karpathy's minbpe.

Start with 256 tokens, one per byte. Then, again and again: find the pair of neighbouring tokens that appears most
often, and give that pair a new token of its own. "t" + "h" -> "th", then "th" + "e" -> "the", and so on.

With a split pattern (like GPT-2's), the text is first cut into words, numbers, spaces and punctuation, and merges
only happen inside those pieces, so a token never crosses a word boundary.

    uv run bpe.py      # compare our BPE (with and without splitting) against tiktoken and HF tokenizers
"""
import json
import time
from collections import Counter
import numpy as np
import regex as re  # like Python's re, but knows \p{L} (any letter) and \p{N} (any number)

# GPT-2's split pattern: 's 't 're..., words with an optional leading space, numbers, punctuation, whitespace
GPT2_SPLIT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def get_stats(ids, counts=None, n=1):
    """Count how often each pair of neighbouring tokens appears (n times per occurrence)."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + n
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

    def __init__(self, pattern=None, merges=()):
        self.pattern = pattern                               # None = merge across everything
        self.merges = {}                                     # (token, token) -> new token
        self.vocab = {i: bytes([i]) for i in range(256)}     # token -> the bytes it stands for
        self.cache = {}                                      # chunk of text -> its tokens
        for pair in merges:                                  # load merges saved by an earlier train()
            self.add_merge(tuple(pair))

    def add_merge(self, pair):
        idx = 256 + len(self.merges)
        self.merges[pair] = idx
        self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]
        return idx

    def chunks(self, text):
        return re.findall(self.pattern, text) if self.pattern else [text]

    def train(self, text, vocab_size):
        # every distinct chunk is handled once, weighted by how often it appears ("the" counted once, x 50,000)
        counts = Counter(self.chunks(text))
        words, freq = [list(w.encode('utf-8')) for w in counts], list(counts.values())
        while len(self.vocab) < vocab_size:
            stats = {}
            for w, n in zip(words, freq):
                get_stats(w, stats, n)
            if not stats:
                break                                        # every chunk is already a single token
            pair = max(stats, key=stats.get)                 # the most common pair
            idx = self.add_merge(pair)
            words = [merge(w, pair, idx) for w in words]

    def encode_chunk(self, text):
        ids = list(text.encode('utf-8'))
        while len(ids) >= 2:
            stats = get_stats(ids)
            # apply merges in the order they were learned: the earliest learned pair that is present
            pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break                                        # nothing left to merge
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text):
        ids = []
        for chunk in self.chunks(text):
            if chunk not in self.cache:                      # the same word is only worked out once
                self.cache[chunk] = self.encode_chunk(chunk)
            ids.extend(self.cache[chunk])
        return ids

    def decode(self, ids):
        return b''.join(self.vocab[i] for i in ids).decode('utf-8', errors='replace')


if __name__ == '__main__':
    import tiktoken
    from tokenizers import Tokenizer as HFTokenizer, models, trainers, pre_tokenizers, decoders

    # the cleaned TinyStories text from checkpoint 1
    chars = json.load(open('data/tinystories/meta.json'))['chars']
    decode_chars = lambda a: ''.join(chars[i] for i in a)
    train_text = decode_chars(np.memmap('data/tinystories/train.bin', dtype=np.uint16, mode='r')[:1_000_000])
    val_text = decode_chars(np.memmap('data/tinystories/val.bin', dtype=np.uint16, mode='r')[:1_000_000])
    sentence = "Once upon a time, there was a little girl named Lily."

    # Hugging Face tokenizers: the same byte-level BPE, written in Rust
    hf = HFTokenizer(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)  # GPT-2 style split
    hf.decoder = decoders.ByteLevel()
    hf_trainer = trainers.BpeTrainer(vocab_size=512, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                     show_progress=False)
    gpt2 = tiktoken.get_encoding('gpt2')  # already trained by OpenAI on web text, 50,257 tokens

    ours_plain, ours_split = Tokenizer(), Tokenizer(GPT2_SPLIT)
    tokenizers = {  # name: (train function or None, encode, decode)
        'ours, no split': (lambda: ours_plain.train(train_text, 512), ours_plain.encode, ours_plain.decode),
        'ours, GPT-2 split': (lambda: ours_split.train(train_text, 512), ours_split.encode, ours_split.decode),
        'HF tokenizers': (lambda: hf.train_from_iterator([train_text], hf_trainer),
                          lambda t: hf.encode(t).ids, hf.decode),
        'tiktoken gpt2': (None, gpt2.encode_ordinary, gpt2.decode),
    }
    print(f"vocab 512 trained on 1 MB, encoding 1 MB of val text\n")
    print(f"{'tokenizer':<20}{'train':>10}{'encode':>12}{'chars/token':>14}{'round trip':>12}")
    for name, (train, encode, decode) in tokenizers.items():
        t = time.time()
        if train:
            train()
        t_train = time.time() - t
        t = time.time()
        ids = encode(val_text)
        t_enc = time.time() - t
        print(f"{name:<20}{t_train:>9.1f}s{1 / t_enc:>8.2f} MB/s{len(val_text) / len(ids):>14.2f}"
              f"{str(decode(ids) == val_text):>12}")
    print()
    for name, (_, encode, decode) in tokenizers.items():
        print(f"{name:<20}" + ' | '.join(decode([i]) for i in encode(sentence)))
