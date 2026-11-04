"""
13_figure2.py

Figure 2: the paper's combined-vs-single comparison at two units of analysis.
Left strip in each panel: one dot per hyperparameter config (n = 432), the
config's MAE with single-study training minus with combined training (what the
paper tests). Right strip: one dot per held-out person, that person's MAE
difference averaged over the same 432 configs. Above 0 = combined is better.
"""
import importlib
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from prep import ROOT

D = os.path.join(ROOT, 'derived')
OUT = os.path.join(ROOT, 'figures')
cache = os.path.join(D, 'person_diffs.csv')

cfg = pd.read_csv(os.path.join(D, 'config_tests.csv'))
cfg['diff'] = cfg.mae_ae_single - cfg.mae_ae_both

if not os.path.exists(cache):
    df = importlib.import_module('06_analyze').load_grid()
    pc = df.groupby(['target', 'dataset', 'config', 'study_id', 'train']).ae.mean().unstack('train').dropna()
    per = pc.groupby(['target', 'dataset', 'study_id']).mean().reset_index()
    per['diff'] = per.single - per.both
    per.to_csv(cache, index=False)
per = pd.read_csv(cache)

CELLS = [('ema_SLEEPING', 'cc', 'Sleep, CrossCheck'), ('ema_SLEEPING', 'sl', 'Sleep, StudentLife'),
         ('ema_STRESSED', 'cc', 'Stress, CrossCheck'), ('ema_STRESSED', 'sl', 'Stress, StudentLife')]
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C_CFG, C_PPL = '#8a8984', '#2a78d6'


def fmt_p(p):
    return 'p < .001' if p < .001 else f'p = {p:.3f}'.replace('0.', '.')


plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 9, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
fig, axes = plt.subplots(1, 4, figsize=(10, 3.8), sharey=True)
rng = np.random.default_rng(2)

for ax, (t, d, title) in zip(axes, CELLS):
    c = cfg[(cfg.target == t) & (cfg.dataset == d)]['diff'].values
    p = per[(per.target == t) & (per.dataset == d)]['diff'].values
    pc = wilcoxon(c, alternative='greater').pvalue
    pp = wilcoxon(p, alternative='greater').pvalue
    ax.axhline(0, color=INK, lw=1, zorder=1)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    for i, (v, color, pv) in enumerate([(c, C_CFG, pc), (p, C_PPL, pp)]):
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=8 if i == 0 else 16, color=color,
                   alpha=0.35 if i == 0 else 0.7, edgecolor='white', lw=0.3, zorder=2)
        se = v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar(i + 0.33, v.mean(), yerr=1.96 * se, fmt='o', ms=5, color=color, mec=INK, mew=0.6,
                    elinewidth=1.6, capsize=0, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f'Configs\n(n = {len(c)})\n{fmt_p(pc)}', f'People\n(n = {len(p)})\n{fmt_p(pp)}'],
                       fontsize=8)
    ax.set_xlim(-0.5, 1.6)
    ax.set_title(title, fontsize=9, color=INK, loc='left')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)

axes[0].set_ylabel('Single-study MAE minus combined MAE\n(above 0 = combined is better)')
fig.text(0.01, -0.07, 'Same models, two units. Configs: each of 432 hyperparameter settings, error averaged over '
         'people (the paper\'s test). People: each held-out person,\nerror averaged over configs. '
         'p: one-sided Wilcoxon signed-rank test. Large markers: mean with 95% CI.',
         fontsize=7.5, color=MUTED)
fig.tight_layout()
for ext in ['png', 'pdf']:
    fig.savefig(os.path.join(OUT, f'figure2.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')

for t, d, title in CELLS:
    c = cfg[(cfg.target == t) & (cfg.dataset == d)]['diff']
    p = per[(per.target == t) & (per.dataset == d)]['diff']
    print(f'{title:20s} configs mean={c.mean():+.4f} p={wilcoxon(c, alternative="greater").pvalue:.2g} | '
          f'people mean={p.mean():+.4f} p={wilcoxon(p, alternative="greater").pvalue:.2g} '
          f'range {p.min():+.3f}..{p.max():+.3f}')
