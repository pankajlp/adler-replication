"""
09_run_grid_uncorrected.py

Same grid as 05_run_grid.py, but StudentLife sleep_duration has the per-person
self-report correction removed (derived/studentlife_uncorrected.csv, from
08_rebuild_sleep.py). Only StudentLife people are held out, since they are the
ones whose features changed. Training sets: sl and both.

Writes derived/grid_uncorrected/<key>.csv.gz (same layout as derived/grid/).
Usage:  python 09_run_grid_uncorrected.py [n_workers]
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from prep import load, dataset, get_loso_cv_data, ROOT
from model import fit_predict, param_combinations, SMOTE_OPTS, NEIGHBOR_OPTS

OUT = os.path.join(ROOT, 'derived', 'grid_uncorrected')
TARGETS = ['ema_SLEEPING', 'ema_STRESSED']
DATASETS = ['sl', 'both']

CC, SL, FEATURES = load(os.path.join(ROOT, 'derived', 'studentlife_uncorrected.csv'))


def key(d, target, smote, neighbors, p):
    return f"{d}_{target}_smote{int(smote)}_nn{neighbors}_lr{p['learning_rate']}_n{p['n_estimators']}_d{p['max_depth']}"


def cost(job):
    d, target, smote, neighbors, p = job
    rows = {'sl': 3, 'both': 60}[d]
    nn = {None: 1.0, 500: 0.9, 100: 0.6, 50: 0.4, 10: 0.1, 5: 0.05}[neighbors]
    return rows * nn * p['n_estimators'] * p['max_depth'] * (1.7 if smote else 1.0)


def run(job):
    d, target, smote, neighbors, p = job
    k = key(*job)
    path = os.path.join(OUT, k + '.csv.gz')
    if os.path.exists(path):
        return k, 0.0
    t0 = time.time()
    out = []
    for t, v in zip(*get_loso_cv_data(dataset(CC, SL, d), FEATURES, target)):
        sid = v.study_id.iloc[0]
        if not sid.startswith('sl'):
            continue
        y_true, y_pred = fit_predict(t, v, FEATURES, target, p, smote, neighbors)
        y_tr = t.loc[t.study_id.str[:2] == 'sl', target].values
        out.append(pd.DataFrame({
            'study_id': sid, 'day': v['day'].astype(str).values, 'y_true': y_true, 'y_pred': y_pred,
            'y_mean': y_tr.mean(), 'y_median': np.median(y_tr)}))
    res = pd.concat(out)
    res.to_csv(path + '.tmp', index=False, compression='gzip')
    os.replace(path + '.tmp', path)
    return k, time.time() - t0


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    jobs = [(d, t, s, n, p) for d in DATASETS for t in TARGETS for s in SMOTE_OPTS
            for n in NEIGHBOR_OPTS for p in param_combinations()]
    todo = sorted([j for j in jobs if not os.path.exists(os.path.join(OUT, key(*j) + '.csv.gz'))], key=cost)
    print(f'{len(jobs)} jobs total, {len(todo)} to do, {n_workers} workers', flush=True)
    t0 = time.time()
    with Pool(n_workers, maxtasksperchild=20) as pool:
        for i, (k, secs) in enumerate(pool.imap_unordered(run, todo), 1):
            print(f'[{i}/{len(todo)}] {k} {secs:.0f}s  elapsed {(time.time() - t0) / 3600:.2f}h', flush=True)
