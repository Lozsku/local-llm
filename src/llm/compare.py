"""Compare runs: a summary table in the terminal plus an overlaid loss-curve plot.

    uv run compare experiments/2026-12-12_smoke-seed*  --plot experiments/noise-floor.png
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

COLUMNS = [
    ("final_val_loss", "val loss", "{:.4f}"),
    ("final_val_bpb", "val bpb", "{:.4f}"),
    ("best_val_loss", "best val", "{:.4f}"),
    ("tokens_per_sec_mean", "tok/s", "{:,.0f}"),
    ("tokens_per_sec_last_quarter", "tok/s (last ¼)", "{:,.0f}"),
    ("peak_mem_mb", "peak MB", "{:,.0f}"),
    ("wall_time_s", "time s", "{:.0f}"),
]


def load(run: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((run / "metrics.json").read_text())
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line]
    return summary, rows


def main() -> None:
    p = argparse.ArgumentParser(description="Compare experiment runs.")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--plot", type=Path, help="save overlaid val-loss and tok/s curves here")
    args = p.parse_args()
    runs = [r for r in args.runs if (r / "metrics.json").exists()]
    data = {r.name: load(r) for r in runs}

    name_w = max(len(n) for n in data) + 2
    header = "run".ljust(name_w) + "".join(c[1].rjust(16) for c in COLUMNS)
    print(header + "\n" + "-" * len(header))
    for name, (s, _) in data.items():
        print(name.ljust(name_w) + "".join(fmt.format(s[k]).rjust(16) for k, _, fmt in COLUMNS))
    if len(data) > 1:
        vals = [s["final_val_loss"] for s, _ in data.values()]
        print(f"\nval loss  mean {statistics.mean(vals):.4f}   std {statistics.stdev(vals):.4f}   "
              f"range {max(vals) - min(vals):.4f}   (n={len(vals)})")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
        for name, (_, rows) in data.items():
            ev = [r for r in rows if "val_loss" in r]
            a1.plot([r["step"] for r in ev], [r["val_loss"] for r in ev], marker="o", ms=3, label=name)
            tr = [r for r in rows if "tokens_per_sec" in r]
            a2.plot([r["elapsed_s"] / 60 for r in tr], [r["tokens_per_sec"] for r in tr], label=name)
        a1.set(xlabel="step", ylabel="val loss", title="Validation loss")
        a2.set(xlabel="minutes", ylabel="tokens / s", title="Throughput over time")
        for a in (a1, a2):
            a.grid(alpha=0.3)
            a.legend(fontsize=8)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)
        print(f"plot -> {args.plot}")


if __name__ == "__main__":
    main()
