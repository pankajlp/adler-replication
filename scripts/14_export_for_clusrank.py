"""
14_export_for_clusrank.py

Exports daily absolute errors for a sample of configs so 15_clusrank.R can run
R's clusrank::clusWilcox.test (method = "rgl") on exactly the data our Python
rosner_test saw. Per cell: up to 10 configs our test calls significant vs the
mean baseline, plus 10 random others, for single and combined training.
"""
import importlib
import os
import numpy as np
import pandas as pd
from prep import ROOT

an = importlib.import_module('06_analyze')
D = os.path.join(ROOT, 'derived')
cfg = pd.read_csv(os.path.join(D, 'config_tests.csv'))
rng = np.random.default_rng(3)

pick = []
for (t, d), x in cfg.groupby(['target', 'dataset']):
    for tr in ['single', 'both']:
        sig = x[x[f'p_mean_{tr}'] < .05].config.tolist()
        sig = list(rng.choice(sig, min(10, len(sig)), replace=False)) if sig else []
        rest = x[~x.config.isin(sig)].config.tolist()
        for c in sig + list(rng.choice(rest, 10, replace=False)):
            pick.append((t, d, tr, c))
pick = pd.DataFrame(pick, columns=['target', 'dataset', 'train', 'config'])

df = an.load_grid()
df = df.merge(pick[['target', 'dataset', 'config']].drop_duplicates())
wide = df.pivot_table(index=['target', 'dataset', 'config', 'study_id', 'day', 'y_true'],
                      columns='train', values=['ae', 'ae_mean']).reset_index()
wide.columns = ['_'.join(c).strip('_') for c in wide.columns]

rows = []
for r in pick.itertuples():
    x = wide[(wide.target == r.target) & (wide.dataset == r.dataset) & (wide.config == r.config)]
    x = x.dropna(subset=[f'ae_{r.train}'])
    py = an.rosner_test(x.reset_index(drop=True), 'ae_mean_single', f'ae_{r.train}', 'study_id')
    rows.append(pd.DataFrame({'target': r.target, 'dataset': r.dataset, 'train': r.train, 'config': r.config,
                              'study_id': x.study_id.values, 'base_ae': x.ae_mean_single.values,
                              'ae': x[f'ae_{r.train}'].values, 'py_W': py[0], 'py_p': py[1]}))
out = pd.concat(rows)
out.to_csv(os.path.join(D, 'clusrank_input.csv.gz'), index=False)
print(len(pick), 'tests,', len(out), 'rows')
