"""
06_analyze.py

Runs on whatever grid configs are finished (derived/grid/*.csv.gz).

Paper's analyses (simple_regression_models_analysis.ipynb):
  A. Per config: clustered Wilcoxon (Rosner-Glynn-Lee, re-implemented from util.rosner_test)
     of baseline AE > model AE, for single-study and combined training. Share of configs p < .05.
  B. Combined vs single: per config, mean over people of per-person MAE; one-sided Wilcoxon
     across configs (ae_single > ae_both).
Our checks:
  C1. Same comparison with people as the unit (per-person MAE averaged over configs).
  C2. A with the training MEDIAN as baseline instead of the mean.
  C3. Share of configs whose predictions are nearly constant (median-like).
  C4. Leave-one-person-out config selection: for each held-out person, pick the config with the
      lowest MAE on the OTHER people, then compare to baselines at the person level.
"""
import glob
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon
from prep import ROOT

GRID = os.path.join(ROOT, 'derived', 'grid')
OUT = os.path.join(ROOT, 'derived')
pat = re.compile(r'(cc|sl|both)_(ema_\w+?)_smote(\d)_nn(\w+)_lr([\d.]+)_n(\d+)_d(\d+)\.csv\.gz$')


def rosner_test(df, baseline_col, treatment_col, groups_col):
    """Same computation as upstream util.rosner_test (H_a: baseline > treatment)."""
    df = df.copy()
    df['diff'] = (df[baseline_col] - df[treatment_col]).values
    df.loc[df['diff'].abs().sort_values().index, 'rank'] = list(range(df.shape[0]))
    df['signed_rank'] = np.sign(df['diff']) * df['rank']
    g = df.groupby(groups_col)['signed_rank'].agg(['mean', 'var', 'count']).reset_index()
    merged = df[[groups_col, 'signed_rank']].merge(g, on=groups_col)
    m, G = g.shape[0], g['count'].sum()
    s2 = np.sum((merged['signed_rank'] - merged['mean']) ** 2) / (G - m)
    go = (G - np.sum(g['count'] ** 2) / G) / (m - 1)
    sa2 = np.sum(g['count'] * (g['mean'] - g['mean'].mean()) ** 2) / (m - 1)
    sa2 = max((sa2 - s2) / go, 0)
    rho = max(sa2 / (sa2 + s2), 0)
    rho_c = rho * (1 + (1 - rho ** 2) / (m - 2.5))
    var_s = np.sum((df['signed_rank'] - df['signed_rank'].mean()) ** 2) / (G - 1)
    g['w'] = g['count'] / (var_s * (1 + (g['count'] - 1) * rho_c))
    W = np.sum(g['w'] * g['mean']) / np.sqrt(np.sum(g['w'] ** 2 * g['mean'] ** 2))
    return W, norm.sf(W)


def load_grid():
    frames = []
    for f in glob.glob(os.path.join(GRID, '*.csv.gz')):
        mt = pat.search(os.path.basename(f))
        d, target, smote, nn, lr, n, depth = mt.groups()
        x = pd.read_csv(f)
        x['train_data'] = d
        x['target'] = target
        x['config'] = f'smote{smote}_nn{nn}_lr{lr}_n{n}_d{depth}'
        frames.append(x)
    df = pd.concat(frames, ignore_index=True)
    df['dataset'] = df.study_id.str[:2]
    df['y_pred'] = df['y_pred'].clip(0, 3)  # notebook clips predictions to [0, 3]
    df['ae'] = (df.y_true - df.y_pred).abs()
    df['ae_mean'] = (df.y_true - df.y_mean).abs()
    df['ae_median'] = (df.y_true - df.y_median).abs()
    df['train'] = np.where(df.train_data == 'both', 'both', 'single')
    return df


def main():
    df = load_grid()
    # Only configs finished for both single and combined training
    done = df.groupby(['target', 'dataset', 'config'])['train'].nunique()
    done = done[done == 2].reset_index()[['target', 'dataset', 'config']]
    df = df.merge(done)
    print('finished configs (single AND combined) per cell:')
    print(done.groupby(['target', 'dataset']).size().to_string(), '\n')

    wide = df.pivot_table(index=['target', 'dataset', 'config', 'study_id', 'day', 'y_true'],
                          columns='train', values=['ae', 'ae_mean', 'ae_median', 'y_pred']).reset_index()
    wide.columns = ['_'.join(c).strip('_') for c in wide.columns]
    wide['ae_mean'] = wide['ae_mean_single']      # baselines don't depend on training set
    wide['ae_median'] = wide['ae_median_single']

    # A + C2: per-config clustered Wilcoxon vs mean and median baselines
    rows = []
    for (t, d, c), x in wide.groupby(['target', 'dataset', 'config']):
        r = dict(target=t, dataset=d, config=c)
        for tr in ['single', 'both']:
            r[f'p_mean_{tr}'] = rosner_test(x, 'ae_mean', f'ae_{tr}', 'study_id')[1]
            r[f'p_median_{tr}'] = rosner_test(x, 'ae_median', f'ae_{tr}', 'study_id')[1]
            # C3: within-person SD of predictions, averaged over people
            r[f'pred_sd_{tr}'] = x.groupby('study_id')[f'y_pred_{tr}'].std().mean()
        per = x.groupby('study_id')[['ae_single', 'ae_both', 'ae_mean', 'ae_median']].mean()
        r.update({f'mae_{k}': v for k, v in per.mean().items()})
        rows.append(r)
    cfg = pd.DataFrame(rows)
    cfg.to_csv(os.path.join(OUT, 'config_tests.csv'), index=False)

    print('A/C2. Share of configs beating the baseline (clustered Wilcoxon p < .05)')
    tab = cfg.groupby(['target', 'dataset']).agg(
        n=('config', 'size'),
        single_vs_mean=('p_mean_single', lambda p: (p < .05).mean()),
        both_vs_mean=('p_mean_both', lambda p: (p < .05).mean()),
        single_vs_median=('p_median_single', lambda p: (p < .05).mean()),
        both_vs_median=('p_median_both', lambda p: (p < .05).mean()),
        near_constant=('pred_sd_single', lambda s: (s < 0.05).mean()))
    print((tab * [1, 100, 100, 100, 100, 100]).round(1).to_string(), '\n')

    print('B. Paper-style test: combined vs single across configs (one-sided, single MAE > combined)')
    print('C1. Same with people as the unit (per-person MAE averaged over configs)')
    for (t, d), x in cfg.groupby(['target', 'dataset']):
        w = wilcoxon(x.mae_ae_single, x.mae_ae_both, alternative='greater')
        pp = wide[(wide.target == t) & (wide.dataset == d)].groupby(['study_id', 'config'])[
            ['ae_single', 'ae_both']].mean().groupby('study_id').mean()
        w2 = wilcoxon(pp.ae_single, pp.ae_both, alternative='greater')
        print(f'  {t:13s} {d}: configs n={len(x):3d} W={w.statistic:8.0f} p={w.pvalue:.2g} | '
              f'people n={len(pp):2d} W={w2.statistic:5.0f} p={w2.pvalue:.2g} '
              f'mean diff={(pp.ae_single - pp.ae_both).mean():+.3f}')
    print()

    print('C4. Leave-one-person-out config selection (selection never sees the held-out person)')
    per = wide.groupby(['target', 'dataset', 'config', 'study_id'])[
        ['ae_single', 'ae_both', 'ae_mean', 'ae_median']].mean().reset_index()
    out = []
    for (t, d), x in per.groupby(['target', 'dataset']):
        for s in x.study_id.unique():
            others = x[x.study_id != s].groupby('config')[['ae_single', 'ae_both']].mean()
            me = x[x.study_id == s].set_index('config')
            out.append(dict(target=t, dataset=d, study_id=s,
                            single=me.loc[others.ae_single.idxmin(), 'ae_single'],
                            both=me.loc[others.ae_both.idxmin(), 'ae_both'],
                            mean_base=me.ae_mean.iloc[0], median_base=me.ae_median.iloc[0],
                            oracle_single=x[x.study_id != s].groupby('config').ae_single.mean().min()))
    sel = pd.DataFrame(out)
    sel.to_csv(os.path.join(OUT, 'lopo_selection.csv'), index=False)
    for (t, d), x in sel.groupby(['target', 'dataset']):
        msg = f'  {t:13s} {d} (n={len(x):2d}): MAE single={x.single.mean():.3f} both={x.both.mean():.3f} ' \
              f'mean-base={x.mean_base.mean():.3f} median-base={x.median_base.mean():.3f}'
        for a, b in [('mean_base', 'single'), ('mean_base', 'both'), ('median_base', 'single'),
                     ('median_base', 'both'), ('single', 'both')]:
            p = wilcoxon(x[a], x[b], alternative='greater').pvalue if (x[a] != x[b]).any() else 1.0
            msg += f'\n      {a} > {b}: p={p:.3f}'
        print(msg)


if __name__ == '__main__':
    main()
