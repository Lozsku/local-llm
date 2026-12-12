"""
Plot train (dashed) and val (solid) loss for one or more runs, in the same dark style as the README visuals.

    uv run plot.py experiments/ts-1M experiments/ts-clean --out=docs/media/cp1-data-size.png --title="..."
    uv run plot.py experiments/a experiments/b --bpb    # val bits per byte instead (compares across tokenizers)
"""
import os
import sys
import csv
import matplotlib
matplotlib.use('Agg')  # draw straight to a file, no window
import matplotlib.pyplot as plt

runs = [a for a in sys.argv[1:] if not a.startswith('--')]
options = dict((a[2:] + '=').split('=')[:2] for a in sys.argv[1:] if a.startswith('--'))
out = options.get('out', 'plot.png')

colors = ['#2dd4bf', '#60a5fa', '#a78bfa', '#f472b6', '#fbbf24', '#4ade80']
plt.rcParams.update({'figure.facecolor': '#0d1117', 'axes.facecolor': '#0d1117', 'axes.edgecolor': '#30363d',
                     'text.color': '#e6edf3', 'axes.labelcolor': '#e6edf3', 'xtick.color': '#8b949e',
                     'ytick.color': '#8b949e', 'grid.color': '#30363d', 'font.size': 12})

plt.figure(figsize=(10, 5.6))
for run, color in zip(runs, colors * 10):
    rows = list(csv.DictReader(open(os.path.join(run, 'log.csv'))))
    steps = [int(r['step']) for r in rows]
    name = os.path.basename(run.rstrip('/'))
    if 'bpb' in options:
        plt.plot(steps, [float(r['val_bpb']) for r in rows], color=color, lw=2.5, label=name)
        continue
    plt.plot(steps, [float(r['val_loss']) for r in rows], color=color, lw=2.5, label=f'{name}  val')
    plt.plot(steps, [float(r['train_loss']) for r in rows], color=color, lw=1.5, ls='--', alpha=0.7)
plt.xlabel('training step')
plt.ylabel('val bits per byte  (lower is better)' if 'bpb' in options else 'loss  (lower is better)')
plt.title(options.get('title', ''), fontsize=15, pad=14)
plt.grid(alpha=0.6)
plt.legend(frameon=False, title=None if 'bpb' in options else 'solid = val, dashed = train',
           title_fontproperties={'size': 10})
plt.tight_layout()
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
plt.savefig(out, dpi=160)
print(f"saved {out}")
