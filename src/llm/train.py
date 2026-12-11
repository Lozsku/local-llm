"""Training entry point.

    uv run train --config configs/smoke.yaml
    uv run train --config configs/smoke.yaml --set train.seed=2 --name smoke-seed2
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import torch

from .config import Config, load_config
from .data import Dataset
from .model import GPT
from .utils import RunLogger, env_info, memory_mb, pick_device, seed_everything, sync


def lr_at(step: int, cfg) -> float:
    """Linear warmup, then cosine decay to min_lr."""
    if step < cfg.warmup_iters:
        return cfg.lr * (step + 1) / cfg.warmup_iters
    progress = (step - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))) * (cfg.lr - cfg.min_lr)


def make_optimizer(model: GPT, cfg) -> torch.optim.Optimizer:
    # weight decay on matrices only; not on biases, norms or embeddings
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "emb" not in n]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2 or "emb" in n]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))


def autocast(device: torch.device, dtype: str):
    if dtype == "float32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=getattr(torch, dtype))


@torch.no_grad()
def evaluate(model, ds, cfg: Config, device, gen) -> dict[str, float]:
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = []
        for _ in range(cfg.train.eval_iters):
            x, y = ds.get_batch(split, cfg.train.batch_size, cfg.model.block_size, device, gen)
            with autocast(device, cfg.train.dtype):
                _, loss = model(x, y)
            losses.append(loss.item())
        out[f"{split}_loss"] = sum(losses) / len(losses)
    out["val_bpb"] = out["val_loss"] / math.log(2) / ds.bytes_per_token
    model.train()
    return out


def write_samples(model, ds, cfg: Config, device) -> str:
    tok = ds.tokenizer()
    gen = torch.Generator().manual_seed(cfg.sample.seed)
    model.eval()
    parts = []
    for prompt in cfg.sample.prompts:
        idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(idx, cfg.sample.max_new_tokens, cfg.sample.temperature,
                             cfg.sample.top_k, generator=gen)
        parts.append(f"=== prompt: {prompt!r} ===\n{tok.decode(out[0].tolist())}\n")
    model.train()
    return "\n".join(parts)


def train(cfg: Config) -> Path:
    device = pick_device(cfg.train.device)
    seed_everything(cfg.train.seed)
    ds = Dataset(cfg.data.data_dir, cfg.data.dataset)
    cfg.model.vocab_size = ds.vocab_size

    model = GPT(cfg.model).to(device)
    opt = make_optimizer(model, cfg.train)
    batch_gen = torch.Generator().manual_seed(cfg.train.seed)   # training batches
    eval_gen = torch.Generator().manual_seed(12345)             # same eval batches every run

    logger = RunLogger(cfg.run.out_dir, cfg.run.name, cfg.to_dict(), env_info(device),
                       tensorboard=cfg.run.tensorboard)
    n_params = model.num_params()
    tokens_per_step = cfg.train.batch_size * cfg.model.block_size
    expected_init = math.log(ds.vocab_size)
    print(f"run dir   {logger.dir}")
    print(f"device    {device}   params {n_params:,}   tokens/step {tokens_per_step:,}")

    init = evaluate(model, ds, cfg, device, eval_gen)
    logger.log(0, **init, expected_init_loss=expected_init)
    print(f"step     0  val {init['val_loss']:.4f}  (expected ln({ds.vocab_size}) = {expected_init:.4f})")

    best_val, peak_mem, tps_history = float("inf"), memory_mb(device), []
    ev = init
    sync(device)
    t_start = t_last = time.perf_counter()
    for step in range(1, cfg.train.max_iters + 1):
        lr = lr_at(step - 1, cfg.train)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = ds.get_batch("train", cfg.train.batch_size, cfg.model.block_size, device, batch_gen)
        with autocast(device, cfg.train.dtype):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.train.grad_clip if cfg.train.grad_clip > 0 else float("inf"))
        opt.step()

        if step % cfg.train.log_interval == 0:
            sync(device)
            now = time.perf_counter()
            tps = cfg.train.log_interval * tokens_per_step / (now - t_last)
            t_last = now
            tps_history.append(tps)
            peak_mem = max(peak_mem, memory_mb(device))
            logger.log(step, loss=loss.item(), lr=lr, grad_norm=grad_norm.item(),
                       tokens_per_sec=tps, mem_mb=memory_mb(device), elapsed_s=now - t_start)

        if step % cfg.train.eval_interval == 0 or step == cfg.train.max_iters:
            ev = evaluate(model, ds, cfg, device, eval_gen)
            best_val = min(best_val, ev["val_loss"])
            logger.log(step, **ev)
            print(f"step {step:5d}  train {ev['train_loss']:.4f}  val {ev['val_loss']:.4f}  "
                  f"bpb {ev['val_bpb']:.4f}  tok/s {tps_history[-1] if tps_history else 0:,.0f}")
            sync(device)
            t_last = time.perf_counter()  # don't count eval time as training time

    sync(device)
    wall = time.perf_counter() - t_start
    logger.write("samples.txt", write_samples(model, ds, cfg, device))

    # the first interval includes one-off MPS kernel compilation; keep it out of the averages
    warm = tps_history[1:] or tps_history
    q = max(1, len(warm) // 4)
    summary = {
        "params": n_params,
        "params_non_embedding": model.num_params(non_embedding=True),
        "steps": cfg.train.max_iters,
        "tokens_seen": cfg.train.max_iters * tokens_per_step,
        "init_val_loss": init["val_loss"],
        "expected_init_loss": expected_init,
        "final_train_loss": ev["train_loss"],
        "final_val_loss": ev["val_loss"],
        "best_val_loss": best_val,
        "final_val_bpb": ev["val_bpb"],
        "tokens_per_sec_mean": sum(warm) / max(1, len(warm)),
        "tokens_per_sec_first_interval": tps_history[0] if tps_history else 0.0,
        "tokens_per_sec_first_quarter": sum(warm[:q]) / q,
        "tokens_per_sec_last_quarter": sum(warm[-q:]) / q,
        "peak_mem_mb": peak_mem,
        "wall_time_s": wall,
        "device": str(device),
    }
    logger.write("metrics.json", json.dumps(summary, indent=2))

    if cfg.run.save_checkpoint:
        ckpt_dir = Path(cfg.run.ckpt_dir) / logger.dir.name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": cfg.to_dict()}, ckpt_dir / "ckpt.pt")
    logger.close()
    print(f"done in {wall / 60:.1f} min   final val {ev['val_loss']:.4f}   bpb {ev['val_bpb']:.4f}")
    print(f"results   {logger.dir}")
    return logger.dir


def main() -> None:
    p = argparse.ArgumentParser(description="Train a model from a YAML config.")
    p.add_argument("--config", required=True)
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   help="override a value, e.g. --set train.lr=3e-4 (repeatable)")
    p.add_argument("--name", help="run name (default: from config)")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.name:
        cfg.run.name = args.name
    train(cfg)


if __name__ == "__main__":
    main()
