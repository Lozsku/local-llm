"""Run bookkeeping: devices, seeds, memory, environment capture and the experiment folder."""
from __future__ import annotations

import datetime as dt
import json
import platform
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

NOTES_TEMPLATE = """# {name}

- **Date:** {date}
- **Commit:** `{commit}`{dirty}
- **Config:** [`config.yaml`](config.yaml) · **Metrics:** [`metrics.json`](metrics.json) · **Samples:** [`samples.txt`](samples.txt)

## Hypothesis
What I expect and why.

## Change
The ONE thing that differs from the baseline.

## Result
val bpb / tok/s / memory / sample quality vs baseline.

## Explanation
Why I think this happened.

## Next
What question this raises.
"""


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sync(device: torch.device) -> None:
    """Wait for queued GPU work, so wall-clock timings are honest."""
    if device.type == "mps":
        torch.mps.synchronize()


def memory_mb(device: torch.device) -> float:
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return 0.0


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def env_info(device: torch.device) -> dict[str, Any]:
    import mlx.core as mx  # imported lazily: only needed for the version string

    commit = _run(["git", "rev-parse", "HEAD"])
    return {
        "git_commit": commit or None,
        "git_dirty": bool(_run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mlx": mx.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "chip": _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
        "memory_gb": round(int(_run(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30, 1),
        "macos": platform.mac_ver()[0],
    }


class RunLogger:
    """Creates experiments/<date>_<name>/ and writes everything a run produces."""

    def __init__(self, out_dir: str, name: str, config: dict, env: dict, tensorboard: bool = True):
        date = dt.date.today().isoformat()
        base = Path(out_dir) / f"{date}_{name}"
        path, i = base, 2
        while path.exists():
            path, i = Path(f"{base}-{i}"), i + 1
        path.mkdir(parents=True)
        self.dir = path
        (path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        (path / "env.json").write_text(json.dumps(env, indent=2))
        commit = (env.get("git_commit") or "unknown")[:7]
        (path / "notes.md").write_text(NOTES_TEMPLATE.format(
            name=path.name, date=date, commit=commit,
            dirty=" (uncommitted changes!)" if env.get("git_dirty") else "",
        ))
        self._metrics = open(path / "metrics.jsonl", "a")
        self.tb = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(log_dir=str(path / "tb"))

    def log(self, step: int, **values: float) -> None:
        self._metrics.write(json.dumps({"step": step, **values}) + "\n")
        self._metrics.flush()
        if self.tb:
            for k, v in values.items():
                if isinstance(v, (int, float)):
                    self.tb.add_scalar(k, v, step)

    def write(self, filename: str, text: str) -> None:
        (self.dir / filename).write_text(text)

    def close(self) -> None:
        self._metrics.close()
        if self.tb:
            self.tb.close()
