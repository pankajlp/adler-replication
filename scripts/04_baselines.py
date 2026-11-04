"""
04_baselines.py

Upstream's baseline predicts the training-set MEAN of the held-out person's
dataset (run_cv.py y_mean). MAE is minimized by the median, so we compare:
  - mean baseline (upstream)
  - median baseline (training median, same dataset)
  - best constant (grid search over 0..3 on training data, min training MAE)
all under the same LOSO folds and the same per-person averaging the paper uses
(mean AE per person, then compared across people).
"""
import numpy as np
import pandas as pd
from prep import load, dataset, get_loso_cv_data

cc, sl, features = load()
rows = []
for d in ['cc', 'sl']:
    for target in ['ema_SLEEPING', 'ema_STRESSED']:
        t_list, v_list = get_loso_cv_data(dataset(cc, sl, d), features, target)
        for t, v in zip(t_list, v_list):
            y_tr, y_te = t[target].values, v[target].values
            grid = np.linspace(0, 3, 301)
            best_c = grid[np.argmin([np.abs(y_tr - c).mean() for c in grid])]
            rows.append(dict(dataset=d, target=target, study_id=v.study_id.iloc[0], n=len(y_te),
                             mae_mean=np.abs(y_te - y_tr.mean()).mean(),
                             mae_median=np.abs(y_te - np.median(y_tr)).mean(),
                             mae_bestconst=np.abs(y_te - best_c).mean(),
                             train_mean=y_tr.mean(), train_median=np.median(y_tr)))
res = pd.DataFrame(rows)
res.to_csv('../derived/baselines_per_person.csv', index=False)

summ = res.groupby(['target', 'dataset']).agg(
    people=('study_id', 'size'), train_mean=('train_mean', 'mean'), train_median=('train_median', 'mean'),
    mae_mean=('mae_mean', 'mean'), mae_median=('mae_median', 'mean'), mae_bestconst=('mae_bestconst', 'mean'),
    median_wins=('mae_median', lambda s: (s < res.loc[s.index, 'mae_mean']).mean()))
print(summ.round(3).to_string())
