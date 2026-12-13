"""
Draw the checkpoint 8 chart from experiments/cp8/*.json (dark palette, for the documentary).

    uv run docs/media/cp8_charts.py
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

q = json.load(open('experiments/cp8/quantize.json'))
spec = json.load(open('experiments/cp8/speculative.json'))
ctx = json.load(open('experiments/cp8/context.json'))
plt.rcParams.update({'figure.facecolor': '#0d1117', 'axes.facecolor': '#0d1117', 'axes.edgecolor': '#30363d',
                     'text.color': '#e6edf3', 'axes.labelcolor': '#e6edf3', 'xtick.color': '#8b949e',
                     'ytick.color': '#8b949e', 'grid.color': '#30363d', 'font.size': 11})
fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.6))

sizes, precs = ['31M', '3.4M', '1.3M'], ['bf16', '8', '4']
cols = {'bf16': '#60a5fa', '8': '#2dd4bf', '4': '#fbbf24'}
for j, p in enumerate(precs):
    vals = [q[f'{s} {p}']['val_bpb'] - q[f'{s} fp32']['val_bpb'] for s in sizes]
    a.bar([i + (j - 1) * 0.26 for i in range(3)], vals, 0.24, color=cols[p], label={'8': 'int8', '4': 'int4'}.get(p, p))
a.set_xticks(range(3), [f'{s}\n{q[f"{s} fp32"]["mb"]:.0f} → {q[f"{s} 4"]["mb"]:.0f} MB' for s in sizes])
a.set_ylabel('bits per byte lost vs fp32')
a.set_title('Quantization: big models shrug off 4 bits', fontsize=12)
a.legend(frameon=False)
a.grid(axis='y', alpha=0.6)

ks = [1, 2, 3, 4, 6, 8]
b.plot(ks, [spec[f'k={k}']['speedup'] for k in ks], 'o-', color='#2dd4bf', lw=2.5, label='speedup')
b.plot(ks, [spec[f'k={k}']['acceptance'] for k in ks], 's--', color='#fbbf24', lw=2, label='guesses accepted')
b.axhline(1, color='#8b949e', lw=1)
b.set_xlabel('words the small model guesses ahead')
b.set_title('Speculative decoding: right 64% of the time, only 1.19× faster', fontsize=12)
b.legend(frameon=False)
b.grid(alpha=0.6)

names = [('RoPE', '#60a5fa'), ('ALiBi', '#2dd4bf'), ('no position', '#f472b6'), ('learned (GPT-2 baseline)', '#8b949e')]
buckets = ['0-128', '128-256', '256-512']
for name, col in names:
    ys = [ctx[name].get(k) for k in buckets]
    xs = [i for i, y in enumerate(ys) if y is not None]
    c.plot(xs, [ys[i] for i in xs], 'o-', color=col, lw=2.5, ms=7, label=name.replace(' (GPT-2 baseline)', ''))
c.axvspan(-0.3, 0.5, color='#8b949e', alpha=0.12, lw=0)
c.set_xticks(range(3), ['0-127\n(trained length)', '128-255', '256-511'])
c.set_ylabel('bits per byte')
c.set_title('Longer than trained: only ALiBi keeps working', fontsize=12)
c.legend(frameon=False)
c.grid(alpha=0.6)
fig.tight_layout()
fig.savefig('docs/media/cp8-inference.png', dpi=160)
print('saved docs/media/cp8-inference.png')
