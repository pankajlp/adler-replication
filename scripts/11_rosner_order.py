"""
11_rosner_order.py

Checks how sensitive the upstream rosner_test is to row order (tied |diff|
values get ranks 0..n-1 in sort order instead of averaged ranks). Reruns the
per-config baseline tests with shuffled rows, and with properly averaged ranks.
"""
import importlib
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

an = importlib.import_module('06_analyze')


def rosner_avg_ranks(df, b, t, g):
    d = (df[b] - df[t]).values
    r = rankdata(np.abs(d))  # average ranks for ties, starting at 1
    x = pd.DataFrame({g: df[g].values, 'sr': np.sign(d) * r})
    x = x[d != 0]
    grp = x.groupby(g)['sr'].agg(['mean', 'count']).reset_index()
    merged = x.merge(grp, on=g)
    m, G = len(grp), grp['count'].sum()
    s2 = np.sum((merged.sr - merged['mean']) ** 2) / (G - m)
    go = (G - np.sum(grp['count'] ** 2) / G) / (m - 1)
    sa2 = max((np.sum(grp['count'] * (grp['mean'] - grp['mean'].mean()) ** 2) / (m - 1) - s2) / go, 0)
    rho = max(sa2 / (sa2 + s2), 0)
    rho_c = rho * (1 + (1 - rho ** 2) / (m - 2.5))
    var_s = np.sum((x.sr - x.sr.mean()) ** 2) / (G - 1)
    w = grp['count'] / (var_s * (1 + (grp['count'] - 1) * rho_c))
    W = np.sum(w * grp['mean']) / np.sqrt(np.sum(w ** 2 * grp['mean'] ** 2))
    return W, norm.sf(W)


df = an.load_grid()
wide = df.pivot_table(index=['target', 'dataset', 'config', 'study_id', 'day', 'y_true'],
                      columns='train', values=['ae', 'ae_mean']).reset_index()
wide.columns = ['_'.join(c).strip('_') for c in wide.columns]
wide['ae_mean'] = wide['ae_mean_single']
wide = wide.dropna(subset=['ae_single', 'ae_both'])

print('share of configs beating mean baseline (p < .05), single / combined')
print('  run: as-is | shuffled rows x3 | averaged ranks')
rng = np.random.default_rng(0)
for (t, d), x in wide.groupby(['target', 'dataset']):
    res = {}
    for tr in ['single', 'both']:
        cols = []
        for mode in ['asis', 's1', 's2', 's3', 'avg']:
            ps = []
            for c, y in x.groupby('config'):
                y = y.reset_index(drop=True)
                if mode.startswith('s'):
                    y = y.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)
                f = rosner_avg_ranks if mode == 'avg' else an.rosner_test
                ps.append(f(y, 'ae_mean', f'ae_{tr}', 'study_id')[1])
            cols.append(100 * np.mean(np.array(ps) < .05))
        res[tr] = cols
    print(f'  {t:13s} {d}: single ' + ' '.join(f'{v:5.1f}' for v in res['single'])
          + ' | combined ' + ' '.join(f'{v:5.1f}' for v in res['both']))
