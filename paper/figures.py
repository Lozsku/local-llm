"""
Every figure of the paper, drawn from the experiment logs (experiments/*/final.json and log.csv), in print style:
white background, Times-like serif (STIX, to match the paper's newtx Times), colorblind-safe colors (Okabe-Ito),
vector PDF sized for a 6.5-inch text column.

    uv run paper/figures.py      # writes paper/figures/*.pdf
"""
import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs('paper/figures', exist_ok=True)
plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.titlesize': 9,
    'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 3,
    'ytick.major.size': 3, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'axes.grid': True,
    'grid.color': '#e3e3e3', 'grid.linewidth': 0.5, 'axes.axisbelow': True, 'lines.linewidth': 1.4,
})
BLUE, ORANGE, GREEN, RED, SKY, PURPLE, GRAY, YELLOW = ('#0072B2', '#E69F00', '#009E73', '#D55E00', '#56B4E9',
                                                       '#CC79A7', '#7f7f7f', '#F0E442')
FULL, HALF = 6.5, 3.15
fin = lambda run: json.load(open(f'experiments/{run}/final.json'))
bpb = lambda run: fin(run)['val_bpb_full']
log = lambda run: list(csv.DictReader(open(f'experiments/{run}/log.csv')))


def save(fig, name):
    fig.savefig(f'paper/figures/{name}.pdf')
    plt.close(fig)
    print('saved', name)


def label(ax, text):
    ax.set_title(text, loc='left', fontsize=9, fontweight='bold', pad=4)


# 1. The whole project in one line ----------------------------------------------------------------------------
steps = [('Characters\n(CP1)', 1.2577, '0.83M'), ('BPE 4096\n(CP2)', 0.8218, '1.86M'),
         ('MLX, no dropout\n(CP4)', 0.7997, '1.86M'), ('Training recipe\n(CP5)', 0.7206, '1.86M'),
         ('Llama-style v2\n(CP6)', 0.7004, '1.32M'), ('31M parameters\n(CP7)', 0.5808, '30.8M')]
fig, ax = plt.subplots(figsize=(FULL, 2.1))
x = np.arange(len(steps))
ax.bar(x, [s[1] for s in steps], width=0.62, color=[GRAY, BLUE, BLUE, BLUE, BLUE, GREEN], zorder=2)
for i, (_, v, p) in enumerate(steps):
    ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
    ax.text(i, 0.04, p, ha='center', va='bottom', fontsize=7, color='white')
ax.set_xticks(x, [s[0] for s in steps])
ax.set_ylabel('bits per byte (val)')
ax.set_ylim(0, 1.42)
ax.grid(axis='x', visible=False)
save(fig, 'progress')

# 2. Tokenization ------------------------------------------------------------------------------------------------
vocab = [(94, 'cp2-char'), (512, 'cp2-bpe512'), (1024, 'cp2-bpe1024'), (2048, 'cp2-bpe2048'), (4096, 'cp2-bpe4096'),
         (8192, 'cp2-bpe8192')]
cpt = [1.00, 2.41, 3.17, 3.66, 3.95, 4.07]
share = [3, 14, 24, 39, 56, 72]
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.2))
a.plot([v for v, _ in vocab], [bpb(r) for _, r in vocab], 'o-', color=BLUE, ms=4, zorder=3, label='5,000 steps')
a.plot(94, bpb('cp2-char-20k'), 's', color=ORANGE, ms=5, zorder=3, label='characters, 20,000 steps\n(same text as 8192)')
for v, r in vocab:
    a.annotate(f'{bpb(r):.3f}', (v, bpb(r)), textcoords='offset points', xytext=(4, 3), fontsize=7)
a.set_xscale('log', base=2)
a.set_xticks([94, 512, 1024, 2048, 4096, 8192], ['chars', '512', '1k', '2k', '4k', '8k'])
a.set_xlabel('vocabulary size')
a.set_ylabel('bits per byte (val)')
a.legend(loc='upper right')
label(a, '(a) Score')
b.plot([v for v, _ in vocab], cpt, 'o-', color=GREEN, ms=4, label='characters per token')
b2 = b.twinx()
b2.plot([v for v, _ in vocab], share, 's--', color=PURPLE, ms=3.5, label='share of parameters in embeddings')
b.set_xscale('log', base=2)
b.set_xticks([94, 512, 1024, 2048, 4096, 8192], ['chars', '512', '1k', '2k', '4k', '8k'])
b.set_xlabel('vocabulary size')
b.set_ylabel('characters per token', color=GREEN)
b2.set_ylabel('% of parameters in embeddings', color=PURPLE)
b2.spines['right'].set_visible(True)
b2.grid(False)
label(b, '(b) Compression vs. embedding cost')
fig.tight_layout(w_pad=2.5)
save(fig, 'tokenizer')

# 3. Context length at a fixed token budget -----------------------------------------------------------------------
ctx = [('128×32', 'cp3-ctx128', 92), ('256×16', 'cp3-ctx256', 78), ('512×8', 'cp3-ctx512', 60),
       ('1024×4', 'cp3-ctx1024', 41), ('128×8\n(control)', 'cp3-ctx128-b8', None)]
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.0))
a.bar(range(5), [bpb(r) for _, r, _ in ctx], color=[BLUE] * 4 + [GRAY], width=0.6, zorder=2)
for i, (_, r, _) in enumerate(ctx):
    a.text(i, bpb(r) + 0.004, f'{bpb(r) + 1e-9:.3f}', ha='center', fontsize=7)
a.set_xticks(range(5), [c[0] for c in ctx])
a.set_ylim(0.78, 0.99)
a.set_ylabel('bits per byte (val)')
a.set_xlabel('context × sequences per step')
label(a, '(a) Score (axis starts at 0.78)')
b.bar(range(4), [c[2] for c in ctx[:4]], color=ORANGE, width=0.6, zorder=2)
b.set_xticks(range(4), [c[0] for c in ctx[:4]])
b.set_ylabel('training tokens/s (thousands)')
b.set_xlabel('context × sequences per step')
label(b, '(b) Speed (PyTorch, MPS)')
fig.tight_layout(w_pad=2.5)
save(fig, 'context')

# 4. PyTorch vs MLX ------------------------------------------------------------------------------------------------
cfg = [('torch-fp32', 'PyTorch fp32'), ('torch-compile', 'PyTorch + compile'), ('torch-bf16', 'PyTorch bf16'),
       ('mlx-nocompile', 'MLX eager'), ('mlx-fp32', 'MLX compiled'), ('mlx-bf16', 'MLX bf16')]
tps = lambda n: float(log(f'cp4-speed/{n}')[-1]['tokens_per_sec'])
sizes = [('tiny', '1.9M'), ('small', '6.9M'), ('medium', '17.4M')]
colors = [SKY, BLUE, '#08306b', '#fdd49e', ORANGE, RED]
fig, ax = plt.subplots(figsize=(FULL, 2.1))
w = 0.13
for j, (key, name) in enumerate(cfg):
    vals = [tps(f'{s}-{key}') / tps(f'{s}-torch-fp32') for s, _ in sizes]
    ax.bar(np.arange(3) + (j - 2.5) * w, vals, w * 0.92, color=colors[j], label=name, zorder=2)
ax.axhline(1, color='black', lw=0.6)
ax.set_xticks(range(3), [f'{s} ({p} params)' for s, p in sizes])
ax.set_ylabel('speed relative to PyTorch fp32')
ax.legend(ncol=6, loc='upper center', bbox_to_anchor=(0.5, 1.16), columnspacing=1, handlelength=1.2)
ax.grid(axis='x', visible=False)
save(fig, 'frameworks')

# 5. Training dynamics ----------------------------------------------------------------------------------------------
lrs = [(3e-4, 'cp5-lr3e-4'), (1e-3, 'cp5-baseline'), (2e-3, 'cp5-lr2e-3'), (3e-3, 'cp5-lr3e-3'), (6e-3, 'cp5-lr6e-3'),
       (1e-2, 'cp5-lr1e-2')]
fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 2.05), gridspec_kw={'width_ratios': [1, 1.15, 1]})
a.plot([l for l, _ in lrs], [bpb(r) for _, r in lrs], 'o-', color=BLUE, ms=4)
a.set_xscale('log')
a.set_xlabel('peak learning rate (AdamW)')
a.set_ylabel('bits per byte (val)')
a.annotate('baseline', (1e-3, bpb('cp5-baseline')), textcoords='offset points', xytext=(4, 4), fontsize=7)
label(a, '(a) Learning rate')
for run, name, col in [('cp5-baseline', 'baseline (AdamW 1e-3, cosine)', GRAY), ('cp5-lr6e-3', 'AdamW 6e-3', SKY),
                       ('cp5-muon0.02', 'Muon 0.02', BLUE), ('cp5-combined-seed1337', 'combined recipe (WSD)', GREEN)]:
    rows = log(run)
    b.plot([int(r['step']) for r in rows], [float(r['val_bpb']) for r in rows], color=col, label=name)
b.axvspan(4000, 5000, color=GREEN, alpha=0.08, lw=0)
b.text(4500, 0.71, 'WSD\ndecay', ha='center', va='bottom', fontsize=7, color=GREEN)
b.set_xlabel('step')
b.set_ylabel('bits per byte (eval batches)')
b.set_ylim(0.69, 1.15)
b.legend(loc='upper right', fontsize=6.3)
label(b, '(b) Training curves')
for run, name, col in [('cp5-baseline', 'lr 1e-3', GRAY), ('cp5-lr1e-2', 'lr 1e-2', RED)]:
    rows = log(run)
    c.plot([int(r['step']) for r in rows], [float(r['grad_norm_max']) for r in rows], 'o-', ms=3, color=col, label=name)
c.set_yscale('log')
c.set_xlabel('step')
c.set_ylabel('max gradient norm per 500 steps')
c.legend()
label(c, '(c) Early gradient spike')
fig.tight_layout(w_pad=1.6)
save(fig, 'training')


def deltas(ax, rows, base, noise, xlim, fmt_params=None):
    rows = sorted(rows, key=lambda r: r[1])
    d = [v - base for _, v, *_ in rows]
    cols = [GREEN if x < -noise else RED if x > noise else GRAY for x in d]
    ax.barh(range(len(rows)), d, color=cols, height=0.62, zorder=2)
    for i, (r, x) in enumerate(zip(rows, d)):
        txt = f'{x:+.3f}' + (f'  ({r[2] / 1e6:.2f}M)' if fmt_params and len(r) > 2 else '')
        ax.text(x + (0.0015 if x >= 0 else -0.0015), i, txt, va='center', ha='left' if x >= 0 else 'right', fontsize=6.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color='black', lw=0.6)
    ax.set_xlim(*xlim)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)


# 6. CP5 ablations --------------------------------------------------------------------------------------------------
cp5 = [('combined recipe', 'combined-seed1337'), ('Muon 0.02', 'muon0.02'), ('Muon 0.01', 'muon0.01'),
       ('lr 6e-3', 'lr6e-3'), ('lr 1e-2', 'lr1e-2'), ('WSD schedule', 'wsd'), ('Muon 0.04', 'muon0.04'),
       ('batch 16 (2× steps)', 'batch16'), ('no weight decay', 'nodecay'), ('Lion 3e-4', 'lion3e-4'),
       ('warmup 1000', 'warmup1000'), ('warmup 0', 'warmup0'), ('no clipping', 'noclip'), ('scaled init', 'scaledinit'),
       ('constant LR', 'constant'), ('batch 64 (½ steps)', 'batch64'), ('Lion 1e-4', 'lion1e-4'),
       ('batch 128 (¼ steps)', 'batch128'), ('lr 3e-4', 'lr3e-4')]
fig, ax = plt.subplots(figsize=(FULL, 3.1))
deltas(ax, [(n, bpb(f'cp5-{r}')) for n, r in cp5], bpb('cp5-baseline'), 0.003, (-0.105, 0.145))
ax.set_xlabel(f'change in bits per byte vs. baseline {bpb("cp5-baseline"):.3f} (negative is better)')
save(fig, 'cp5_ablations')

# 7. CP6 ablations --------------------------------------------------------------------------------------------------
cp6 = [('RoPE', 'rope'), ('QK-norm', 'qknorm'), ('SwiGLU', 'swiglu'), ('RMSNorm', 'rmsnorm'), ('no biases', 'nobias'),
       ('8 heads of 16', 'heads8'), ('ALiBi', 'alibi'), ('GQA (2 kv heads)', 'gqa2'), ('2 layers × 180', 'wide'),
       ('tied embeddings', 'tied'), ('2 heads of 64', 'heads2'), ('8 layers × 92', 'deep'), ('MQA (1 kv head)', 'mqa'),
       ('no position encoding', 'nopos'), ('post-norm', 'postnorm'), ('v2: all winners', 'v2'),
       ('v2 + tied embeddings', 'v2-tied')]
fig, ax = plt.subplots(figsize=(FULL, 2.95))
deltas(ax, [(n, bpb(f'cp6-{r}'), fin(f'cp6-{r}')['params']) for n, r in cp6], bpb('cp6-baseline'), 0.002,
       (-0.046, 0.062), fmt_params=True)
ax.set_xlabel(f'change in bits per byte vs. GPT-2-style baseline {bpb("cp6-baseline"):.3f} (negative is better)')
save(fig, 'cp6_ablations')

# 8. Scaling ---------------------------------------------------------------------------------------------------------
sz = ['1.3M', '3.4M', '7.4M', '11M', '19M', '31M']
n = np.array([fin(f'cp7-size-{s}')['params'] for s in sz])
y = np.array([bpb(f'cp7-size-{s}') for s in sz])
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.4))
slope, icept = np.polyfit(np.log(n), np.log(y), 1)
g = np.geomspace(n[0] * 0.8, n[-1] * 1.25)
a.plot(g, np.exp(icept) * g ** slope, '--', color=GRAY, lw=1, label=f'power-law fit, exponent {slope:.3f}')
a.plot(n, y, 'o-', color=BLUE, ms=4, label='20.5M training tokens each')
for xx, yy, s in zip(n, y, sz):
    a.annotate(f'{yy:.3f}', (xx, yy), textcoords='offset points', xytext=(3, 4), fontsize=7)
a.set_xscale('log')
a.set_yscale('log')
a.set_yticks([0.58, 0.6, 0.62, 0.65, 0.7], ['0.58', '0.60', '0.62', '0.65', '0.70'])
a.minorticks_off()
a.set_xlabel('parameters')
a.set_ylabel('bits per byte (val)')
a.legend(loc='upper right')
label(a, '(a) Fixed data')
iso = [('1.3M', 'iso-1.3M', 42400), ('3.4M', 'iso-3.4M', 16200), ('7.4M', 'iso-7.4M', 7570), ('11M', 'size-11M', 5000),
       ('31M', 'iso-31M', 1810)]
n = np.array([fin(f'cp7-{r}')['params'] for _, r, _ in iso])
y = np.array([bpb(f'cp7-{r}') for _, r, _ in iso])
tpp = [s * 4096 / p for (_, _, s), p in zip(iso, n)]
c2, c1, c0 = np.polyfit(np.log(n), y, 2)
best = np.exp(-c1 / (2 * c2))
g = np.geomspace(n[0] * 0.8, n[-1] * 1.25)
b.plot(g, c2 * np.log(g) ** 2 + c1 * np.log(g) + c0, '--', color=GRAY, lw=1,
       label=f'quadratic fit in log N: minimum {best / 1e6:.1f}M')
b.plot(n, y, 'o', color=ORANGE, ms=5, zorder=3, label=r'$C = 1.37\times10^{15}$ FLOPs each')
offsets = [(16, 6), (-18, -22), (18, -22), (0, 6), (-6, 6)]
for xx, yy, t, off in zip(n, y, tpp, offsets):
    b.annotate(f'{yy:.3f}\n{t:.1f} tok/param', (xx, yy), textcoords='offset points', xytext=off, ha='center',
               fontsize=6.5)
b.axvline(3.4e6, color=BLUE, lw=0.8, ls=':')
b.text(3.5e6, 0.645, '20 tok/param\n(Chinchilla)', color=BLUE, fontsize=6.5)
b.set_xscale('log')
b.set_ylim(0.57, 0.69)
b.set_xlabel('parameters N (tokens D = C / 6N)')
b.set_ylabel('bits per byte (val)')
b.text(0.03, 0.97, f'each point: $C = 1.37\\times10^{{15}}$ FLOPs\ndashed: quadratic fit in log N,\nminimum at {best / 1e6:.1f}M parameters',
       transform=b.transAxes, va='top', fontsize=6.5)
label(b, '(b) Fixed compute (IsoFLOP)')
fig.tight_layout(w_pad=2.5)
save(fig, 'scaling')

# 9. Inference -------------------------------------------------------------------------------------------------------
if os.path.exists('experiments/cp8/cache.json') and os.path.exists('experiments/cp8/sampling.json'):
    cache = json.load(open('experiments/cp8/cache.json'))
    samp = json.load(open('experiments/cp8/sampling.json'))
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.35))
    for m, col, name in [('31M', BLUE, '31M'), ('1.3M', ORANGE, '1.3M')]:
        lens = [64, 256, 512]
        a.plot(lens, [cache[f'{m} n={L}']['cache'] for L in lens], 'o-', color=col, ms=4, label=f'{name}, KV cache')
        a.plot(lens, [cache[f'{m} n={L}']['no_cache'] for L in lens], 's--', color=col, ms=3.5,
               label=f'{name}, recompute')
    a.set_xlabel('tokens generated')
    a.set_ylabel('tokens/s (background priority)')
    a.set_xticks([64, 256, 512])
    a.set_ylim(0, 820)
    a.legend(fontsize=6.3, ncol=2, loc='upper center')
    label(a, '(a) KV cache')
    for name, r in samp.items():
        col = GRAY if 'greedy' in name else (GREEN if 'min-p' in name else (RED if 'rep' in name else BLUE))
        b.plot(r['distinct_2'], r['judge_bpb'], 'o', color=col, ms=4)
        off = {'temp 0.8': (-30, 4), 'top-p 0.9': (5, 3), 'min-p 0.1': (5, -6), 'temp 0.5': (5, -4),
               'top-k 40': (-34, 4), 'temp 0.8 + rep 1.3': (5, -2), 'temp 1.0': (-34, 2)}.get(name, (4, 2))
        b.annotate(name, (r['distinct_2'], r['judge_bpb']), textcoords='offset points', xytext=off, fontsize=6.3)
    b.set_xlabel('distinct-2 across 20 stories (diversity)')
    b.set_ylabel('bits per byte under a 19M judge')
    b.set_xlim(-0.02, 0.95)
    label(b, '(b) Sampling: diversity vs. fluency')
    fig.tight_layout(w_pad=2.5)
    save(fig, 'inference')

# 10. Speculative decoding, batching, long context ---------------------------------------------------------------------
if all(os.path.exists(f'experiments/cp8/{n}.json') for n in ('speculative', 'batching', 'context')):
    spec = json.load(open('experiments/cp8/speculative.json'))
    bat = json.load(open('experiments/cp8/batching.json'))
    ctx = json.load(open('experiments/cp8/context.json'))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 2.1))
    ks = [1, 2, 3, 4, 6, 8]
    a.plot(ks, [spec[f'k={k}']['speedup'] for k in ks], 'o-', color=BLUE, ms=4, label='speedup vs. 31M alone')
    a.plot(ks, [spec[f'k={k}']['acceptance'] for k in ks], 's--', color=ORANGE, ms=3.5, label='draft acceptance rate')
    a.axhline(1, color='black', lw=0.6)
    a.set_xlabel('draft tokens per round $k$')
    a.set_ylim(0.4, 1.3)
    a.legend(fontsize=6.3, loc='lower left')
    label(a, '(a) Speculative decoding')
    bs = [1, 2, 4, 8, 16]
    b.plot(bs, [bat[f'batch {x}']['total tok/s'] for x in bs], 'o-', color=BLUE, ms=4, label='total tokens/s')
    b.plot(bs, [bat[f'batch {x}']['total tok/s'] / bat['batch 1']['total tok/s'] * 0 + 175 * x for x in bs], ':',
           color=GRAY, lw=1, label='perfect scaling')
    b.set_xscale('log', base=2)
    b.set_yscale('log', base=2)
    b.set_xticks(bs, [str(x) for x in bs])
    b.set_yticks([128, 256, 512, 1024, 2048], ['128', '256', '512', '1k', '2k'])
    b.minorticks_off()
    b.set_xlabel('stories generated at once')
    b.legend(fontsize=6.3, loc='upper left')
    for x in bs:
        b.annotate(f"{bat[f'batch {x}']['ms per step']:.1f} ms", (x, bat[f'batch {x}']['total tok/s']),
                   textcoords='offset points', xytext=(3, -9), fontsize=6)
    label(b, '(b) Batching (31M)')
    buckets = ['0-128', '128-256', '256-512']
    for name, col, mk in [('RoPE', BLUE, 'o'), ('ALiBi', GREEN, 's'), ('no position', RED, '^'),
                          ('learned (GPT-2 baseline)', GRAY, 'D')]:
        ys = [ctx[name].get(bk) for bk in buckets]
        xs = [i for i, y in enumerate(ys) if y is not None]
        c.plot(xs, [ys[i] for i in xs], marker=mk, color=col, ms=4, label=name.replace(' (GPT-2 baseline)', ''))
    c.axvspan(-0.3, 0.5, color=GRAY, alpha=0.08, lw=0)
    c.text(0.1, 1.18, 'trained\nlength', fontsize=6.5, color=GRAY, ha='center', va='top')
    c.set_xticks(range(3), ['0-127', '128-255', '256-511'])
    c.set_xlim(-0.3, 2.3)
    c.set_xlabel('token position in a 512-token window')
    c.set_ylabel('bits per byte (val)')
    c.set_ylim(0.62, 1.2)
    c.legend(fontsize=6.3, loc='upper center', bbox_to_anchor=(0.55, 1.0))
    label(c, '(c) Longer than trained')
    fig.tight_layout(w_pad=1.4)
    save(fig, 'inference2')

# 11. Evaluation (CP9) -----------------------------------------------------------------------------------------------
if all(os.path.exists(f'experiments/cp9/{n}.json') for n in ('judge', 'metrics', 'probes', 'judge_key')):
    judge = json.load(open('experiments/cp9/judge.json'))
    met = json.load(open('experiments/cp9/metrics.json'))
    key = json.load(open('experiments/cp9/judge_key.json'))
    sc = json.load(open('experiments/cp9/judge_scores.json'))
    models = ['v2 1.3M', 'v2 1.3M, 8.5x data', 'v2 3.4M', 'v2 11M', 'v2 31M', 'GPT-2 style 1.86M']
    short = ['v2 1.3M', 'v2 1.3M\n8.5× data', 'v2 3.4M', 'v2 11M', 'v2 31M', 'GPT-2\n1.86M']
    dims, dcol = ['grammar', 'consistency', 'creativity', 'plot'], [GRAY, BLUE, ORANGE, GREEN]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw={'width_ratios': [1.6, 1]})
    w = 0.19
    for j, (d, col) in enumerate(zip(dims, dcol)):
        a.bar(np.arange(6) + (j - 1.5) * w, [judge[m][d] for m in models], w * 0.92, color=col, label=d, zorder=2)
    avg = [judge[m]['average'] for m in models]
    se = [np.std([np.mean([sc[s][d] for d in dims]) for s, k in key.items() if k['model'] == m], ddof=1) / np.sqrt(10)
          for m in models]
    a.errorbar(np.arange(6), avg, yerr=se, fmt='D', color='black', ms=3.5, capsize=2, lw=0.8, label='average ± s.e.',
               zorder=3)
    a.set_xticks(range(6), short)
    a.set_ylim(0, 10.5)
    a.set_ylabel('judge score (1-10)')
    a.legend(ncol=5, fontsize=6.2, loc='upper center', columnspacing=0.8, handlelength=1)
    a.grid(axis='x', visible=False)
    label(a, '(a) Blinded judge, 10 stories per model')
    vals = [100 * met[m]['16-gram overlap'] for m in models] + [100 * met['validation text (control), 16-gram overlap']]
    b.barh(range(7), vals, color=[BLUE] * 6 + [GRAY], height=0.6, zorder=2)
    for i, v in enumerate(vals):
        b.text(v + 0.15, i, f'{v:.1f}%', va='center', fontsize=6.5)
    b.set_yticks(range(7), [s.replace('\n', ' ') for s in short] + ['real val. stories'])
    b.invert_yaxis()
    b.set_xlim(0, 8.8)
    b.set_xlabel('16-token windows also in training text')
    b.grid(axis='y', visible=False)
    label(b, '(b) Copying check')
    fig.tight_layout(w_pad=1.5)
    save(fig, 'evaluation')
