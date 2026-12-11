"""Config system: YAML file -> dataclasses, with `--set a.b=value` overrides.

Every run saves its fully resolved config, so a run folder always says exactly
what settings produced it.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 0          # filled in from the dataset's meta.json
    block_size: int = 128        # context length
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    bias: bool = True
    tie_embeddings: bool = False  # ablation #6
    scaled_init: bool = False     # GPT-2 residual scaling, checkpoint 5


@dataclass
class DataConfig:
    dataset: str = "shakespeare_char"
    data_dir: str = "data"


@dataclass
class TrainConfig:
    seed: int = 1337
    device: str = "auto"          # auto | mps | cpu
    dtype: str = "float32"        # float32 | bfloat16 (autocast)
    batch_size: int = 32
    max_iters: int = 2000
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_iters: int = 50
    log_interval: int = 25


@dataclass
class SampleConfig:
    prompts: list[str] = field(default_factory=lambda: ["\n"])
    max_new_tokens: int = 300
    temperature: float = 0.8
    top_k: int = 0
    seed: int = 42


@dataclass
class RunConfig:
    name: str = "run"
    out_dir: str = "experiments"
    ckpt_dir: str = "checkpoints"
    tensorboard: bool = True
    save_checkpoint: bool = True


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sample: SampleConfig = field(default_factory=SampleConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _coerce(val: Any, type_name: str, where: str) -> Any:
    """YAML reads `3e-4` as a string (it wants `3.0e-4`); convert to the declared type or fail."""
    try:
        if type_name == "float" and not isinstance(val, bool):
            return float(val)
        if type_name == "int" and not isinstance(val, bool):
            if isinstance(val, float) and not val.is_integer():
                raise ValueError
            return int(val)
        if type_name == "bool":
            if isinstance(val, bool):
                return val
            raise ValueError
        if type_name == "str":
            return str(val)
        if type_name.startswith("list"):
            return list(val) if isinstance(val, (list, tuple)) else [val]
    except (TypeError, ValueError):
        raise TypeError(f"config '{where}' expects {type_name}, got {val!r}") from None
    return val


def _apply(section: Any, values: dict[str, Any], where: str) -> None:
    fields = {f.name: f for f in dataclasses.fields(section)}
    for key, val in values.items():
        if key not in fields:
            raise KeyError(f"unknown config key '{where}.{key}' (known: {sorted(fields)})")
        setattr(section, key, _coerce(val, str(fields[key].type), f"{where}.{key}"))


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    cfg = Config()
    if path:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        for sec_name, values in raw.items():
            if not hasattr(cfg, sec_name):
                raise KeyError(f"unknown config section '{sec_name}'")
            _apply(getattr(cfg, sec_name), values or {}, sec_name)
    for item in overrides or []:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise ValueError(f"override must look like section.key=value, got '{item}'")
        dotted, raw_val = item.split("=", 1)
        sec_name, key = dotted.split(".", 1)
        if not hasattr(cfg, sec_name):
            raise KeyError(f"unknown config section '{sec_name}'")
        _apply(getattr(cfg, sec_name), {key: yaml.safe_load(raw_val)}, sec_name)
    return cfg
