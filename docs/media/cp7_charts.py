"""
Draw the checkpoint 7 scaling charts from experiments/cp7-*/final.json.

    uv run docs/media/cp7_charts.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

final = lambda run: json.load(open(f'experiments/cp7-{run}/final.json'))
tokens_per_step = 32 * 128
plt.rcParams.update({'figure.facecolor': '#0d1117', 'axes.facecolor': '#0d1117', 'axes.edgecolor': '#30363d',
                     'text.color': '#e6edf3', 'axes.labelcolor': '#e6edf3', 'xtick.color': '#8b949e',
                     'ytick.color': '#8b949e', 'grid.color': '#30363d', 'font.size': 12})
blue, amber = '#60a5fa', '#fbbf24'

# 1. same data (20.5M tokens): score against size, log-log, with a power-law fit
sizes = ['1.3M', '3.4M', '7.4M', '11M', '19M', '31M']
n = np.array([final(f'size-{s}')['params'] for s in sizes])
b = np.array([final(f'size-{s}')['val_bpb_full'] for s in sizes])
slope, icept = np.polyfit(np.log(n), np.log(b), 1)
fig, ax = plt.subplots(figsize=(10, 5.6))
grid = np.geomspace(n[0] * 0.8, n[-1] * 1.25)
ax.plot(grid, np.exp(icept) * grid ** slope, color='#8b949e', ls='--', lw=1.5,
        label=f'power law fit: bpb ∝ params^{slope:.3f}')
ax.plot(n, b, 'o-', color=blue, lw=2.5, ms=9, label='same data: 20.5M tokens each')
for x, y, s in zip(n, b, sizes):
    ax.annotate(f'{s}\n{y:.3f}', (x, y), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=10)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_yticks([0.58, 0.6, 0.62, 0.65, 0.7], ['0.58', '0.60', '0.62', '0.65', '0.70'])
ax.minorticks_off()
ax.set_xlabel('parameters')
ax.set_ylabel('final exam bits per byte (log)')
ax.set_title('Bigger keeps winning, by less each time', fontsize=15, pad=14)
ax.grid(alpha=0.6)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig('docs/media/cp7-scaling.png', dpi=160)

# 2. same compute (1.37e15 FLOPs): the U
iso = ['1.3M', '3.4M', '7.4M', '11M', '31M']
runs = [f'iso-{s}' if s != '11M' else 'size-11M' for s in iso]
n = np.array([final(r)['params'] for r in runs])
b = np.array([final(r)['val_bpb_full'] for r in runs])
steps = [42400, 16200, 7570, 5000, 1810]
tpp = [s * tokens_per_step / p for s, p in zip(steps, n)]
a2, a1, a0 = np.polyfit(np.log(n), b, 2)
best = np.exp(-a1 / (2 * a2))
fig, ax = plt.subplots(figsize=(10, 5.6))
grid = np.geomspace(n[0] * 0.8, n[-1] * 1.25)
ax.plot(grid, a2 * np.log(grid) ** 2 + a1 * np.log(grid) + a0, color='#8b949e', ls='--', lw=1.5,
        label=f'parabola fit: best at {best / 1e6:.1f}M parameters')
ax.plot(n, b, 'o', color=amber, ms=11, label='same compute: 1.37e15 FLOPs each')
for x, y, s, t in zip(n, b, iso, tpp):
    ax.annotate(f'{s}  {y:.3f}\n{t:.1f} tokens/param', (x, y), textcoords='offset points', xytext=(0, 14),
                ha='center', fontsize=10)
ax.axvline(3.4e6, color=blue, lw=1, ls=':')
ax.text(3.4e6, 0.664, ' Chinchilla: 20 tokens/param', color=blue, fontsize=10)
ax.set_xscale('log')
ax.set_ylim(0.58, 0.67)
ax.set_xlabel('parameters (smaller models read more tokens)')
ax.set_ylabel('final exam bits per byte')
ax.set_title('Fixed compute: too small or too big both lose', fontsize=15, pad=14)
ax.grid(alpha=0.6)
ax.legend(frameon=False, loc='lower right')
fig.tight_layout()
fig.savefig('docs/media/cp7-isoflop.png', dpi=160)
print(f'power law slope {slope:.4f}; isoflop best {best / 1e6:.2f}M params, '
      f'{1.3723e15 / (6 * best) / best:.1f} tokens/param')
print('saved docs/media/cp7-scaling.png, docs/media/cp7-isoflop.png')
