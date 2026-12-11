"""Generate text from a saved checkpoint.

    uv run sample --ckpt checkpoints/<run>/ckpt.pt --prompt "ROMEO:"
"""
from __future__ import annotations

import argparse

import torch

from .config import ModelConfig
from .data import Dataset
from .model import GPT
from .utils import pick_device


def main() -> None:
    p = argparse.ArgumentParser(description="Sample from a trained checkpoint.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    device = pick_device(args.device)
    model = GPT(ModelConfig(**cfg["model"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = Dataset(cfg["data"]["data_dir"], cfg["data"]["dataset"]).tokenizer()
    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    gen = torch.Generator().manual_seed(args.seed)
    out = model.generate(idx, args.tokens, args.temperature, args.top_k, generator=gen)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
