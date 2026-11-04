"""
12_figure1.py

Figure 1: per-person MAE relative to the training-median baseline, for the mean
baseline and the leave-one-person-out selected single-study and combined
models (derived/lopo_selection.csv from 06_analyze.py). Zero = no better than
predicting the median.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prep import ROOT

sel = pd.read_csv(os.path.join(ROOT, 'derived', 'lopo_selection.csv'))
OUT = os.path.join(ROOT, 'figures')

CELLS = [('ema_SLEEPING', 'cc', 'Sleep, CrossCheck'), ('ema_SLEEPING', 'sl', 'Sleep, StudentLife'),
         ('ema_STRESSED', 'cc', 'Stress, CrossCheck'), ('ema_STRESSED', 'sl', 'Stress, StudentLife')]
CONDS = [('mean_base', 'Mean\nbaseline', '#8a8984'), ('single', 'Selected\nsingle-study', '#2a78d6'),
         ('both', 'Selected\ncombined', '#eb6834')]
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'

plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 9, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
fig, axes = plt.subplots(1, 4, figsize=(10, 3.6), sharey=True)
rng = np.random.default_rng(1)

for ax, (t, d, title) in zip(axes, CELLS):
    x = sel[(sel.target == t) & (sel.dataset == d)]
    ax.axhline(0, color=INK, lw=1, zorder=1)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    for i, (col, _, color) in enumerate(CONDS):
        diff = (x[col] - x.median_base).values
        jit = rng.uniform(-0.18, 0.18, len(diff))
        ax.scatter(i + jit, diff, s=14, color=color, alpha=0.55, edgecolor='white', lw=0.4, zorder=2)
        m = diff.mean()
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        ax.errorbar(i + 0.32, m, yerr=1.96 * se, fmt='o', ms=5, color=color, mec=INK, mew=0.6,
                    elinewidth=1.6, capsize=0, zorder=3)
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels([c[1] for c in CONDS], fontsize=8)
    ax.set_xlim(-0.5, 2.6)
    ax.set_title(f'{title}\n(n = {len(x)} people)', fontsize=9, color=INK, loc='left')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)

axes[0].set_ylabel('MAE minus median-baseline MAE\n(above 0 = worse than predicting the median)')
fig.text(0.01, -0.04, 'Dots: one per held-out person. Large markers: mean with 95% CI. Models were chosen '
         'from all 432 configs using every person except the one being scored.', fontsize=7.5, color=MUTED)
fig.tight_layout()
for ext in ['png', 'pdf']:
    fig.savefig(os.path.join(OUT, f'figure1.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
print('saved', OUT)

for t, d, title in CELLS:
    x = sel[(sel.target == t) & (sel.dataset == d)]
    print(title, ' '.join(f'{c}={(x[c] - x.median_base).mean():+.3f}' for c, _, _ in CONDS),
          'range', round((x[[c for c, _, _ in CONDS]].values - x.median_base.values[:, None]).min(), 3),
          round((x[[c for c, _, _ in CONDS]].values - x.median_base.values[:, None]).max(), 3))
