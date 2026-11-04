"""
10_compare_uncorrected.py

For StudentLife held-out people, compares model error with the shipped
(self-report-corrected) sleep_duration vs. the uncorrected rebuild, on the
configs finished in both derived/grid and derived/grid_uncorrected.
"""
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from prep import ROOT

D = os.path.join(ROOT, 'derived')


def per_person(folder, name):
    rows = []
    for f in glob.glob(os.path.join(D, folder, '*.csv.gz')):
        k = os.path.basename(f)[:-7]
        x = pd.read_csv(f)
        x = x[x.study_id.str.startswith('sl')]
        x['ae'] = (x.y_true - x.y_pred.clip(0, 3)).abs()
        g = x.groupby('study_id').ae.mean().rename(name).reset_index()
        g['train'], g['target'], g['config'] = k.split('_ema_')[0], 'ema_' + k.split('_ema_')[1].split('_smote')[0], \
            'smote' + k.split('_smote')[1]
        rows.append(g)
    return pd.concat(rows) if rows else pd.DataFrame()


a = per_person('grid', 'mae_corrected')
b = per_person('grid_uncorrected', 'mae_uncorrected')
m = a.merge(b, on=['study_id', 'train', 'target', 'config'])
print('configs compared per cell:')
print(m.groupby(['target', 'train']).config.nunique().to_string(), '\n')

for (t, tr), x in m.groupby(['target', 'train']):
    pp = x.groupby('study_id')[['mae_corrected', 'mae_uncorrected']].mean()
    p = wilcoxon(pp.mae_uncorrected, pp.mae_corrected, alternative='greater').pvalue
    cfg = x.groupby('config')[['mae_corrected', 'mae_uncorrected']].mean()
    print(f'{t:13s} train={tr:4s} people={len(pp):2d}  MAE corrected={pp.mae_corrected.mean():.3f} '
          f'uncorrected={pp.mae_uncorrected.mean():.3f}  diff={(pp.mae_uncorrected - pp.mae_corrected).mean():+.3f} '
          f'(people-level p={p:.3f})  best config: {cfg.mae_corrected.min():.3f} vs {cfg.mae_uncorrected.min():.3f}')
