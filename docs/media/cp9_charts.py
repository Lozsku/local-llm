"""
Draw the checkpoint 9 chart from experiments/cp9/*.json (dark palette, for the documentary).

    uv run docs/media/cp9_charts.py
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

judge = json.load(open('experiments/cp9/judge.json'))
met = json.load(open('experiments/cp9/metrics.json'))
plt.rcParams.update({'figure.facecolor': '#0d1117', 'axes.facecolor': '#0d1117', 'axes.edgecolor': '#30363d',
                     'text.color': '#e6edf3', 'axes.labelcolor': '#e6edf3', 'xtick.color': '#8b949e',
                     'ytick.color': '#e6edf3', 'grid.color': '#30363d', 'font.size': 12})
models = ['v2 1.3M', 'v2 3.4M', 'v2 1.3M, 8.5x data', 'v2 11M', 'GPT-2 style 1.86M', 'v2 31M']
names = ['1.3M', '3.4M', '1.3M, 8.5× data', '11M', 'GPT-2 style 1.86M', '31M']
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={'width_ratios': [1.4, 1]})

dims = [('grammar', '#8b949e'), ('consistency', '#60a5fa'), ('plot', '#2dd4bf')]
w = 0.26
for j, (d, col) in enumerate(dims):
    a.barh([i + (j - 1) * w for i in range(6)], [judge[m][d] for m in models], w * 0.9, color=col, label=d)
for i, m in enumerate(models):
    a.text(judge[m]['grammar'] + 0.12, i - w, f"avg {judge[m]['average']:.1f}", va='center', fontsize=10, color='#e6edf3')
a.set_yticks(range(6), names)
a.set_xlim(0, 10.6)
a.set_xlabel('blinded judge score (1-10), 10 stories per model')
a.set_title('Grammar is easy. Keeping the story straight is not.', fontsize=13)
a.legend(frameon=False, loc='upper right')
a.grid(axis='x', alpha=0.6)

vals = [100 * met[m]['16-gram overlap'] for m in models] + [100 * met['validation text (control), 16-gram overlap']]
cols = ['#60a5fa'] * 6 + ['#fbbf24']
b.barh(range(7), vals, color=cols, height=0.6)
for i, v in enumerate(vals):
    b.text(v + 0.12, i, f'{v:.1f}%', va='center', fontsize=11)
b.set_yticks(range(7), names + ['real stories (control)'])
b.set_xlim(0, 8.8)
b.set_xlabel('16-token stretches that also appear in the training text')
b.set_title('The models remix; they do not copy', fontsize=13)
b.grid(axis='x', alpha=0.6)
fig.tight_layout()
fig.savefig('docs/media/cp9-evaluation.png', dpi=160)
print('saved docs/media/cp9-evaluation.png')
