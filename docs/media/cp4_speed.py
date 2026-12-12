"""
Draw the checkpoint 4 speed chart from experiments/cp4-speed/.

    uv run docs/media/cp4_speed.py
"""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

runs = [('torch-fp32', 'PyTorch fp32'), ('torch-compile', 'PyTorch + torch.compile'), ('torch-bf16', 'PyTorch bf16'),
        ('mlx-nocompile', 'MLX, not compiled'), ('mlx-fp32', 'MLX fp32 (compiled)'), ('mlx-bf16', 'MLX bf16')]
sizes = [('tiny', 'tiny  1.9M'), ('small', 'small  6.9M'), ('medium', 'medium  17.4M')]
tps = lambda name: float(list(csv.DictReader(open(f'experiments/cp4-speed/{name}/log.csv')))[-1]['tokens_per_sec'])

plt.rcParams.update({'figure.facecolor': '#0d1117', 'axes.facecolor': '#0d1117', 'axes.edgecolor': '#30363d',
                     'text.color': '#e6edf3', 'axes.labelcolor': '#e6edf3', 'xtick.color': '#8b949e',
                     'ytick.color': '#e6edf3', 'font.size': 12})
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
for ax, (size, title) in zip(axes, sizes):
    base = tps(f'{size}-torch-fp32')
    speedup = [tps(f'{size}-{r}') / base for r, _ in runs]
    colors = ['#60a5fa' if r.startswith('torch') else '#fbbf24' for r, _ in runs]
    ax.barh(range(len(runs)), speedup, color=colors, height=0.6)
    for i, v in enumerate(speedup):
        ax.text(v + 0.03, i, f'{v:.2f}×', va='center', fontsize=11)
    ax.axvline(1, color='#8b949e', lw=1, ls=':')
    ax.set_title(f'{title} parameters\nPyTorch fp32 = {base / 1000:.0f}k tokens/s', fontsize=12)
    ax.set_xlim(0, 2.75)
    ax.set_xlabel('speed vs PyTorch fp32')
    ax.invert_yaxis()
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
axes[0].set_yticks(range(len(runs)), [label for _, label in runs])
fig.suptitle('Training speed on the M5 MacBook Air: PyTorch (blue) vs MLX (amber)', fontsize=15)
fig.tight_layout()
fig.savefig('docs/media/cp4-speed.png', dpi=160)
print('saved docs/media/cp4-speed.png')
