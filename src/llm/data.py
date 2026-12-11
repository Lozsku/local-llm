"""Datasets: prepare once into uint16 .bin files, then sample random windows via memmap.

    uv run prepare --dataset shakespeare_char
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


class CharTokenizer:
    """The simplest tokenizer: one token per character."""

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}

    @classmethod
    def from_meta(cls, meta: dict) -> "CharTokenizer":
        return cls(meta["chars"])

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids) -> str:
        return "".join(self.chars[int(i)] for i in ids)


def prepare_shakespeare_char(data_dir: Path, val_fraction: float = 0.1) -> dict:
    out = data_dir / "shakespeare_char"
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "input.txt"
    if not raw.exists():
        print(f"downloading {SHAKESPEARE_URL}")
        urllib.request.urlretrieve(SHAKESPEARE_URL, raw)
    text = raw.read_text(encoding="utf-8")
    tok = CharTokenizer(sorted(set(text)))
    split = int(len(text) * (1 - val_fraction))
    train_text, val_text = text[:split], text[split:]
    for name, part in (("train", train_text), ("val", val_text)):
        np.array(tok.encode(part), dtype=np.uint16).tofile(out / f"{name}.bin")
    meta = {
        "dataset": "shakespeare_char",
        "tokenizer": "char",
        "vocab_size": tok.vocab_size,
        "chars": tok.chars,
        "train_tokens": len(train_text),
        "val_tokens": len(val_text),
        # needed to turn per-token loss into bits per byte
        "val_bytes": len(val_text.encode("utf-8")),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"vocab={tok.vocab_size}  train={len(train_text):,}  val={len(val_text):,} tokens -> {out}")
    return meta


PREPARERS = {"shakespeare_char": prepare_shakespeare_char}


class Dataset:
    """Random fixed-length windows from a uint16 token file."""

    def __init__(self, data_dir: str | Path, name: str):
        self.dir = Path(data_dir) / name
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} missing; run: uv run prepare --dataset {name}")
        self.meta = json.loads(meta_path.read_text())
        self.splits = {
            s: np.memmap(self.dir / f"{s}.bin", dtype=np.uint16, mode="r") for s in ("train", "val")
        }

    @property
    def vocab_size(self) -> int:
        return self.meta["vocab_size"]

    @property
    def bytes_per_token(self) -> float:
        return self.meta["val_bytes"] / self.meta["val_tokens"]

    def tokenizer(self) -> CharTokenizer:
        return CharTokenizer.from_meta(self.meta)

    def get_batch(self, split: str, batch_size: int, block_size: int, device, gen: torch.Generator):
        data = self.splits[split]
        ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen).tolist()
        x = np.stack([data[i : i + block_size] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1 : i + 1 + block_size] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def main() -> None:
    p = argparse.ArgumentParser(description="Download and tokenize a dataset.")
    p.add_argument("--dataset", default="shakespeare_char", choices=sorted(PREPARERS))
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()
    PREPARERS[args.dataset](Path(args.data_dir))


if __name__ == "__main__":
    main()
