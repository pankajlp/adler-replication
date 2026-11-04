"""Table 6 column check: per-config Rosner tests of combined vs single training.

The paper's Table 6 columns are labelled BC, BS, SC, CS. Our counts of configs beating
the mean baseline (06_analyze.py) match the paper's SC and CS columns exactly. This
script computes the combined-vs-single tests the notebook also runs (cell 30, 'pval'
and 'reverse_pval') to see whether they match the paper's BC and BS columns.
"""
import os
import sys

import numpy as np
import pandas as pd
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)

sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module

an = import_module('06_analyze')

PAPER = {  # (target, dataset): (BC, BS, SC, CS) without BH correction, from article.xml
    ('ema_SLEEPING', 'cc'): (67, 24, 19, 18),
    ('ema_SLEEPING', 'sl'): (35, 19, 46, 44),
    ('ema_STRESSED', 'cc'): (86, 28, 21, 18),
    ('ema_STRESSED', 'sl'): (16, 9, 4, 7),
}


def main():
    df = an.load_grid()
    rows = []
    for (target, ds), x in df.groupby(['target', 'dataset']):
        piv = x.pivot_table(index=['config', 'study_id', 'day'], columns='train',
                            values='ae').reset_index().dropna()
        for cfg, t in piv.groupby('config'):
            _, p_both = an.rosner_test(t, 'single', 'both', 'study_id')   # H_a: combined better
            _, p_single = an.rosner_test(t, 'both', 'single', 'study_id')  # H_a: single better
            rows.append((target, ds, cfg, p_both, p_single))
    r = pd.DataFrame(rows, columns=['target', 'dataset', 'config', 'p_both_better', 'p_single_better'])
    r.to_csv(os.path.join(an.OUT, 'table6_combined_vs_single.csv'), index=False)
    base = pd.read_csv(os.path.join(an.OUT, 'config_tests.csv'))
    print('target        ds  | combined>single  single>combined | combined>mean  single>mean | paper BC BS SC CS')
    for k, (bc, bs, sc, cs) in PAPER.items():
        a = r[(r.target == k[0]) & (r.dataset == k[1])]
        b = base[(base.target == k[0]) & (base.dataset == k[1])]
        print(f'{k[0]:13s} {k[1]}  | {(a.p_both_better < .05).sum():15d} {(a.p_single_better < .05).sum():16d} |'
              f' {(b.p_mean_both < .05).sum():13d} {(b.p_mean_single < .05).sum():12d} | {bc:8d} {bs:2d} {sc:2d} {cs:2d}')


if __name__ == '__main__':
    main()


def bh_and_intersections():
    """BH (q = .25, pooled over all cells as in notebook cell 35) and intersection columns."""
    r = pd.read_csv(os.path.join(an.OUT, 'table6_combined_vs_single.csv'))
    b = pd.read_csv(os.path.join(an.OUT, 'config_tests.csv'))[['target', 'dataset', 'config', 'p_mean_both', 'p_mean_single']]
    m = r.merge(b, on=['target', 'dataset', 'config'])
    cols = ['p_both_better', 'p_single_better', 'p_mean_both', 'p_mean_single']
    for c in cols:
        p = m[c].sort_values()
        rank = np.arange(1, len(p) + 1)
        ok = p.values < rank / len(p) * .25
        k = rank[ok].max() if ok.any() else 0
        m[c + '_bh'] = m.index.isin(p.index[:k])
    m['comb_and'] = (m.p_mean_both < .05) & (m.p_both_better < .05)
    m['single_and'] = (m.p_mean_single < .05) & (m.p_single_better < .05)
    print('\nBH (q = .25, pooled): combined>single, single>combined, combined>mean, single>mean; then intersections (no BH)')
    print(m.groupby(['target', 'dataset'])[[c + '_bh' for c in cols] + ['comb_and', 'single_and']].sum())


if __name__ == '__main__':
    bh_and_intersections()
