"""
Draw the checkpoint 5 charts from experiments/cp5-*/final.json.

    uv run docs/media/cp5_charts.py
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

bpb = lambda run: json.load(open(f'experiments/cp5-{run}/final.json'))['val_bpb_full']
plt.rcParams.update({'figure.facecolor': '#0d1117', 'axes.facecolor': '#0d1117', 'axes.edgecolor': '#30363d',
                     'text.color': '#e6edf3', 'axes.labelcolor': '#e6edf3', 'xtick.color': '#8b949e',
                     'ytick.color': '#8b949e', 'grid.color': '#30363d', 'font.size': 12})

# 1. the learning rate U-shape
lrs = [('lr3e-4', 3e-4), ('baseline', 1e-3), ('lr2e-3', 2e-3), ('lr3e-3', 3e-3), ('lr6e-3', 6e-3), ('lr1e-2', 1e-2)]
plt.figure(figsize=(10, 5.6))
plt.plot([lr for _, lr in lrs], [bpb(r) for r, _ in lrs], color='#2dd4bf', lw=2.5, marker='o', ms=9)
for r, lr in lrs:
    plt.annotate(f'{bpb(r):.3f}', (lr, bpb(r)), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=11)
plt.xscale('log')
plt.xlabel('peak learning rate (AdamW)')
plt.ylabel('final exam bits per byte  (lower is better)')
plt.title('Learning rate: a steep left wall, a wide flat floor', fontsize=15, pad=14)
plt.grid(alpha=0.6)
plt.tight_layout()
plt.savefig('docs/media/cp5-lr-sweep.png', dpi=160)

# 2. every experiment against the baseline
runs = [('lr6e-3', 'lr 6e-3'), ('wsd', 'WSD schedule'), ('batch16', 'batch 16 (2x steps)'), ('nodecay', 'no weight decay'),
        ('lion3e-4', 'Lion lr 3e-4'), ('warmup1000', 'warmup 1000'), ('warmup0', 'warmup 0'), ('noclip', 'no clipping'),
        ('scaledinit', 'scaled init'), ('constant', 'constant schedule'), ('batch64', 'batch 64 (½ steps)'),
        ('muon0.02', 'Muon 0.02'), ('combined-seed1337', 'combined recipe')]
runs.sort(key=lambda r: bpb(r[0]))
base = bpb('baseline')
deltas = [bpb(r) - base for r, _ in runs]
plt.figure(figsize=(10, 6.4))
plt.barh(range(len(runs)), deltas, height=0.6,
         color=['#4ade80' if d < -0.002 else '#f472b6' if d > 0.002 else '#8b949e' for d in deltas])
for i, d in enumerate(deltas):
    plt.text(d + (0.002 if d >= 0 else -0.002), i, f'{d:+.3f}', va='center', ha='left' if d >= 0 else 'right',
             fontsize=11)
plt.yticks(range(len(runs)), [label for _, label in runs], color='#e6edf3')
plt.gca().invert_yaxis()
plt.axvline(0, color='#8b949e', lw=1)
plt.xlim(-0.1, 0.05)
plt.xlabel(f'change in bits per byte vs baseline {base:.3f}  (left is better; gray = within noise)')
plt.title('One change at a time, then all the winners together', fontsize=15, pad=14)
plt.tight_layout()
plt.savefig('docs/media/cp5-experiments.png', dpi=160)
print('saved docs/media/cp5-lr-sweep.png, docs/media/cp5-experiments.png')
