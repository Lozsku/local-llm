"""
Draw the checkpoint 6 chart from experiments/cp6-*/final.json.

    uv run docs/media/cp6_charts.py
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

bpb = lambda run: json.load(open(f'experiments/cp6-{run}/final.json'))['val_bpb_full']
params = lambda run: json.load(open(f'experiments/cp6-{run}/final.json'))['params']
plt.rcParams.update({'figure.facecolor': '#0d1117', 'axes.facecolor': '#0d1117', 'axes.edgecolor': '#30363d',
                     'text.color': '#e6edf3', 'axes.labelcolor': '#e6edf3', 'xtick.color': '#8b949e',
                     'ytick.color': '#8b949e', 'grid.color': '#30363d', 'font.size': 12})

runs = [('rope', 'RoPE'), ('qknorm', 'QK-norm'), ('swiglu', 'SwiGLU'), ('rmsnorm', 'RMSNorm'), ('nobias', 'no biases'),
        ('heads8', '8 heads of 16'), ('alibi', 'ALiBi'), ('gqa2', 'GQA, 2 kv heads'), ('wide', '2 layers × 180'),
        ('tied', 'tied embeddings'), ('heads2', '2 heads of 64'), ('deep', '8 layers × 92'), ('mqa', 'MQA, 1 kv head'),
        ('nopos', 'no position info'), ('postnorm', 'post-norm'), ('v2', 'v2: all winners'),
        ('v2-tied', 'v2 + tied embeddings')]
runs.sort(key=lambda r: bpb(r[0]))
base = bpb('baseline')
deltas = [bpb(r) - base for r, _ in runs]
plt.figure(figsize=(10, 7))
plt.barh(range(len(runs)), deltas, height=0.6,
         color=['#4ade80' if d < -0.002 else '#f472b6' if d > 0.002 else '#8b949e' for d in deltas])
for i, (d, (r, _)) in enumerate(zip(deltas, runs)):
    note = f'{d:+.3f}  ({params(r) / 1e6:.2f}M)'
    plt.text(d + (0.001 if d >= 0 else -0.001), i, note, va='center', ha='left' if d >= 0 else 'right', fontsize=10)
plt.yticks(range(len(runs)), [label for _, label in runs], color='#e6edf3')
plt.gca().invert_yaxis()
plt.axvline(0, color='#8b949e', lw=1)
plt.xlim(-0.04, 0.06)
plt.xlabel(f'change in bits per byte vs GPT-2 baseline {base:.3f}  (left is better; gray = within noise)')
plt.title('From GPT-2 to Llama style, one change at a time', fontsize=15, pad=14)
plt.tight_layout()
plt.savefig('docs/media/cp6-architecture.png', dpi=160)
print('saved docs/media/cp6-architecture.png')
