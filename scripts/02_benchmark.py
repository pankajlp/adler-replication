"""
02_benchmark.py

Times single fits for the slowest grid cells to estimate the full rerun cost.
"""
import time
from prep import load, dataset, get_loso_cv_data
from model import fit_predict

cc, sl, features = load()
for d, target in [('both', 'ema_STRESSED'), ('cc', 'ema_SLEEPING'), ('sl', 'ema_SLEEPING')]:
    t, v = get_loso_cv_data(dataset(cc, sl, d), features, target)
    for smote in [False, True]:
        for depth, n_est in [(3, 100), (10, 1000)]:
            params = dict(loss='huber', learning_rate=0.1, n_estimators=n_est, max_depth=depth, random_state=42)
            t0 = time.time()
            fit_predict(t[0], v[0], features, target, params, smote, None)
            print(f'{d:4s} {target:13s} smote={smote!s:5s} depth={depth:2d} n={n_est:4d}: {time.time() - t0:6.1f}s')
